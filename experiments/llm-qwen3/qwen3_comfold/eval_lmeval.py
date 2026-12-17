"""Zero-shot likelihood on the reconstructed Qwen3. Export IDs and outcomes only."""

import re
from contextlib import contextmanager
from importlib.metadata import version
from string import ascii_uppercase

BASE7 = ("arc_easy", "arc_challenge", "hellaswag", "piqa", "openbookqa",
         "winogrande", "lambada_openai")
BBH_GENERATION = ("dyck_languages", "multistep_arithmetic_two", "object_counting", "word_sorting")
_BBH_LITERAL = {
    "boolean_expressions": ("True", "False"),
    "causal_judgement": ("Yes", "No"),
    "formal_fallacies": ("valid", "invalid"),
    "navigate": ("Yes", "No"),
    "sports_understanding": ("yes", "no"),
    "web_of_lies": ("Yes", "No"),
}


@contextmanager
def likelihood_model(model, tokenizer, *, batch_size=1):
    from lm_eval.models.huggingface import HFLM

    if version("lm-eval") != "0.4.9.2":
        raise RuntimeError("expected lm-eval 0.4.9.2")
    before = sum(p.numel() for p in model.parameters())
    cache, training = model.config.use_cache, model.training
    try:
        model.config.use_cache = False
        lm = HFLM(pretrained=model, tokenizer=tokenizer, backend="causal",
                  batch_size=batch_size, softmax_dtype="float32", add_bos_token=False)
        if lm.model is not model or before != sum(p.numel() for p in lm.model.parameters()):
            raise RuntimeError("lm-eval changed the reconstructed model or its parameter count")
        yield lm
    finally:
        model.config.use_cache = cache
        model.train(training)


def _score(model, tokenizer, tasks, batch_size, limit):
    from lm_eval.evaluator import evaluate

    for task in tasks.values():
        if task.get_config("output_type") not in {"loglikelihood", "multiple_choice"}:
            raise ValueError("generation tasks must be scored separately")
        task.set_config(key="num_fewshot", value=0)
        task.set_fewshot_seed(seed=17)
    with likelihood_model(model, tokenizer, batch_size=batch_size) as lm:
        result = evaluate(lm=lm, task_dict=tasks, limit=limit, log_samples=True,
                          apply_chat_template=False, bootstrap_iters=0, write_out=False)
    summary = {}
    for name in tasks:
        items = []
        for sample in result["samples"][name]:
            item = dict(item_id=sample["doc_id"], acc=int(sample["acc"]))
            if "acc_norm" in sample:
                item["acc_norm"] = int(sample["acc_norm"])
            items.append(item)
        metrics = {key: sum(row[key] for row in items) / len(items)
                   for key in ("acc", "acc_norm") if key in items[0]}
        summary[name] = dict(items=items, **metrics)
    return dict(tasks=summary, limit=limit, num_fewshot=0,
                parameters=sum(p.numel() for p in model.parameters()))


def evaluate_base7(model, tokenizer, *, batch_size=1, limit=None, revisions=None):
    """Full labeled splits or the first ≤1,000 items per task for a Stage-1 screen."""
    from lm_eval.tasks import TaskManager

    if limit is not None and (type(limit) is not int or not 1 <= limit <= 1000):
        raise ValueError("screen limit must be an integer between 1 and 1000")
    configs = [dict(task=name, dataset_kwargs=dict(revision=revisions[name]))
               for name in BASE7] if revisions is not None else list(BASE7)
    tasks = TaskManager().load_task_or_group(configs)
    result = _score(model, tokenizer, tasks, batch_size, limit)
    result["macro"] = sum(result["tasks"][name]["acc"] for name in BASE7) / len(BASE7)
    result["scope"] = "full" if limit is None else "stage1_screen"
    result["revisions"] = revisions
    return result


def _options(doc):
    return doc["choices"] if "choices" in doc else doc["options"]


def _labels(doc):
    return list(ascii_uppercase[:len(_options(doc))])


def _prompt(doc):
    choices = "\n".join(f"{letter}. {option}" for letter, option in zip(_labels(doc), _options(doc)))
    return f"{doc['question'].strip()}\n{choices}\nAnswer:"


def _index(key, choices):
    if isinstance(key, str) and not key.isdigit():
        return choices.index(key.strip())
    i = int(key)
    if not 0 <= i < len(choices):
        raise ValueError("answer outside the available choices")
    return i


def _mmlu_target(doc):
    return _index(doc["answer"], _labels(doc))


def _redux_target(doc):
    # The harness's Redux 2.0 OK split keeps valid items with an indexed answer.
    corrected = doc.get("correct_answer")
    if corrected in (None, ""):
        return _mmlu_target(doc)
    return _index(corrected, _labels(doc))


def _pro_target(doc):
    return _index(doc["answer_index"], _labels(doc))


def _bbh_choices(subject, doc):
    if subject in _BBH_LITERAL:
        return list(_BBH_LITERAL[subject])
    options = doc["input"].rsplit("Options:", 1)[-1]
    labels = re.findall(r"(?<!\S)\([A-Z]\)(?=\s|$)", options)
    if len(labels) < 2 or labels != [f"({x})" for x in ascii_uppercase[:len(labels)]]:
        raise ValueError(f"no ordered multiple-choice set for {subject}")
    return labels


def mc_task(suite, *, revision, subject=None):
    """Build a standalone lm-eval task. All choices follow a single answer prefix."""
    paths = dict(mmlu="cais/mmlu", redux="fxmarty/mmlu-redux-2.0-ok",
                 pro="TIGER-Lab/MMLU-Pro", bbh="SaylorTwift/bbh")
    if not revision or (suite != "pro" and not subject):
        raise ValueError("supply a pinned data revision and a subject for subject splits")
    config = dict(task=f"{suite}_{subject or 'all'}_likelihood",
                  dataset_path=paths[suite], dataset_kwargs=dict(revision=revision),
                  test_split="test", output_type="multiple_choice", num_fewshot=0,
                  target_delimiter=" ", metric_list=[dict(metric="acc", aggregation="mean",
                                                           higher_is_better=True)])
    if suite == "bbh":
        if subject in BBH_GENERATION:
            raise ValueError(f"{subject} requires separate free-response generation")

        def choices(doc):
            return _bbh_choices(subject, doc)

        def target(doc):
            return choices(doc).index(doc["target"].strip())

        config.update(dataset_name=subject, doc_to_text="Q: {{input}}\nAnswer:",
                      doc_to_choice=choices, doc_to_target=target)
    else:
        if suite == "pro":
            if subject:
                def subset(dataset):
                    return dataset.filter(lambda row: row["category"] == subject)
                config["process_docs"] = subset
        else:
            config["dataset_name"] = subject
        config.update(doc_to_text=_prompt, doc_to_choice=_labels,
                      doc_to_target=dict(mmlu=_mmlu_target, redux=_redux_target, pro=_pro_target)[suite])
    return config


def evaluate_mc(model, tokenizer, configs, *, batch_size=1):
    """Evaluate explicit Stage-2 likelihood definitions, independently of generation."""
    from lm_eval.api.task import ConfigurableTask

    tasks = {c["task"]: ConfigurableTask(config=c) for c in configs}
    result = _score(model, tokenizer, tasks, batch_size, None)
    result["revisions"] = {c["task"]: c["dataset_kwargs"]["revision"] for c in configs}
    return result


def math_indices(subject_sizes):
    """Take one quarter of MATH in split order. Alphabetical order breaks ties."""
    if sum(subject_sizes.values()) != 5000:
        raise ValueError("expected the 5,000-problem MATH test split")
    subjects = sorted(subject_sizes, key=lambda s: (-(subject_sizes[s] % 4), s))
    extra = 1250 - sum(size // 4 for size in subject_sizes.values())
    return {s: list(range(0 if i < extra else 3, subject_sizes[s], 4))
            for i, s in enumerate(subjects)}
