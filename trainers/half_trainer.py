"""Keep the first and last two Primus blocks and run a three-block middle cycle four times."""
from middle_trainer import COLIPRIMiddleTrainer
from pilot_trainer import FifteenEpochPilot


class COLIPRIHalfTrainer(COLIPRIMiddleTrainer):
    middle_start, middle_end = 2, 14
    source_triple = (5, 9, 13)
    core_initializers = (0, 1, 2)
    calls = core_initializers * 4

    @classmethod
    def middle_sources(cls):
        return cls.source_triple


class COLIPRIHalfUntiedTrainer(COLIPRIHalfTrainer):
    core_initializers = (0, 1, 2) * 4
    calls = tuple(range(12))


class COLIPRIHalfShallowTrainer(COLIPRIHalfTrainer):
    calls = (0, 1, 2)


class COLIPRIHalfPilotTrainer(FifteenEpochPilot, COLIPRIHalfTrainer):
    pass


class COLIPRIHalfUntiedPilotTrainer(FifteenEpochPilot, COLIPRIHalfUntiedTrainer):
    pass


class COLIPRIHalfShallowPilotTrainer(FifteenEpochPilot, COLIPRIHalfShallowTrainer):
    pass
