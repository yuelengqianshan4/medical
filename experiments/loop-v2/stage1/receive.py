"""Mirror the matrix events to the requested local JSONs and append-only Markdown."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEST = Path('/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer')
REPORT = DEST/'STAGE1_DIAGNOSTICS.md'
FILES = {'stage1_arm0.json','stage1_arm2_shallow8.json','stage1_arm1_align.json',
         'stage1_arm1_phaseode.json','stage1_arm3_amr.json'}
TITLES = {0:'原生 16 层',2:'同块非循环 8 层',1:'PhaseODE',3:'可学习路由 AMR'}


def record(tag, lines):
    mark = f'<!-- stage1 {tag} -->'
    if mark in REPORT.read_text():
        return
    with REPORT.open('a') as report:
        report.write('\n'+mark+'\n\n'+'\n'.join(lines)+'\n')
        report.flush()
        os.fsync(report.fileno())


def fmt(value, digits=2, scale=1):
    return '—' if value is None else f'{value*scale:.{digits}f}'


def pct(x):
    return fmt(x,2,100)


def online(x):
    arm,e = x['arm'],x['epoch']
    if e==5:
        v=x['validation']
        record(f'online-{arm}',[f'## Arm {arm} {TITLES[arm]}分割训练','',f"每个在线验证点使用 {v['iterations']} 个全局步，共 {v['global_patches']} 个裁块，半数按前景居中。"])
    v,t=x['validation'],x['train']
    record(f'online-{arm}-{e}',[
        f"第 {e} 轮（更新 {t['step']}）训练损失 {fmt(t['mean_loss'],4)}，在线 Mean FG Dice {pct(v['mean_patch_pooled_fg_dice'])}%，"
        f"肾脏含肿块、肿块、肿瘤 Dice 分别为 {pct(v['regions']['kidney_and_masses']['dice'])}%、{pct(v['regions']['masses']['dice'])}%、{pct(v['regions']['tumor']['dice'])}%。"])


def milestone(x):
    step=x['step']
    if step==0:
        record('alignment-monitor',['## Arm 1 无标签自对齐','','目标是冻结的官方 COLIPRI-CRM。8 个固定监测裁块来自训练折，这些患者也在 391 例无标签 CT 池中。'])
    lines=[f"**自对齐第 {step} 步**",'','| 深度 | 相对 L2 | 注意力池化余弦 | 均值投影余弦 |','|---|---:|---:|---:|']
    for d,c in x['means'].items():
        lines.append(f"| {d} | {fmt(c['rel_l2'],4)} | {fmt(c['cos_attn'],4)} | {fmt(c['cos_proj'],4)} |")
    record(f'alignment-{step}',lines)


def alignment_report(v,name):
    record('alignment-finished',[
        f"无标签自对齐已完成 {v['optimizer_step']:,} 次更新、{v['images_seen']:,} 个 CT 裁块，实际用时 {fmt(v['wall_seconds']/60)} 分钟。独立的对齐阶段使用恒定学习率 {v['optimizer']['learning_rate']:g}。仅编码器权重进入下一阶段，分割解码器重新初始化。[对齐 JSON]({name})"])


def section(name,v):
    if name=='stage1_arm1_align.json':
        alignment_report(v,name)
        return
    arm=v['arm']; t=v['training']; ev=v['evaluation']; dt=ev['timing']
    lines=[f"### Arm {arm} 终点结果",'',
           f"{t['optimizer_steps']} 次分割参数更新，{t['real_train_patches']:,} 个裁块，"
           f"训练总墙钟 {fmt(t['total_wall_seconds']/60)} 分钟，98 例验证墙钟 {fmt(dt['val_98_case_wall_s']/60)} 分钟。"
           f"每卡峰值分配显存取最大值，训练 {fmt(max(r['allocated_bytes'] for r in t['rank_peaks'])/2**30)} GiB，验证 {fmt(max(dt['peak_allocated_bytes_per_rank'].values())/2**30)} GiB。"
           f"可训练参数 {t['trainable_parameters']:,}。[完整 JSON]({name})",'',
           '| 档位 | Mean FG Dice % | 肾脏含肿块 % | 肿块 % | 肿瘤 % | Mean NSD % | 单窗编码 ms | 较 Arm 0 加速 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,d in ev['depths'].items():
        m=d['metrics']; r=m['regions']
        lines.append(f"| {k} | {pct(m['mean_fg_dice'])} | {pct(r['kidney_and_masses']['dice'])} | {pct(r['masses']['dice'])} | {pct(r['tumor']['dice'])} | {pct(m['mean_nsd'])} | {fmt(d['encoder_b1_ms'])} | {fmt(d['encoder_speedup_vs_arm0'])}× |")
    obs=t.get('foreground_observed',{})
    if obs:
        lines+=['','| 实际采样 | 裁块数 | 强制前景数 | 按肾实质/肿瘤/囊肿命中 |','|---|---:|---:|---|']
        for k,label in [('train','训练'),('val','六次在线验证')]:
            row=obs[k]; counts=row['actual_by_class']
            lines.append(f"| {label} | {row['patches']} | {row['requested_slots']} | {counts['1']} / {counts['2']} / {counts['3']} |")
    lines+=['','| 档位 | 肿瘤内侧边界召回 % | ≤4 cm 肿瘤 Dice % | 囊肿阳性病例囊肿 Dice % | 零重叠肿瘤分量/全部分量 | 零重叠病例 | case_00417 肿瘤→囊肿 % |','|---|---:|---:|---:|---:|---:|---:|']
    for k,d in ev['depths'].items():
        m=d['metrics']
        lines.append(f"| {k} | {pct(m['boundary_recall'])} | {pct(m['small_tumor']['tumor_dice'])} | {pct(m['cyst_positive']['cyst_dice'])} | {m['zero_overlap_tumor_components']}/{m['tumor_components']} | {m['zero_overlap_tumor_cases']} | {pct(m['case_00417']['tumor_to_cyst_fraction'])} |")
    lines+=['','| 档位 | 盲测 8 例池化/投影余弦 | 验证 16 例池化/投影余弦 |','|---|---:|---:|']
    for k,d in ev['depths'].items():
        a=d['multimodal']
        lines.append('| '+k+' | '+' | '.join(f"{fmt(a[c]['cos_attn'],4)} / {fmt(a[c]['cos_proj'],4)}" for c in ('blind8','val16'))+' |')
    if ev.get('adaptive'):
        lines+=['','同一份 PhaseODE 检查点在一次病例遍历中计算四种深度。自适应表复用 L8、L16 的逐窗 logits；可部署成本对每个窗口计 L8，对继续窗口另计完整 L16。理想上界假设提前知道出口。验证墙钟含所有深度和阈值的联合评估。','',
                '| 阈值 | L8 退出窗口 % | Mean FG % | Tumor Dice % | 相对 Arm 0 的有效编码加速 | 提前知道出口的上界 |',
                '|---:|---:|---:|---:|---:|---:|']
        for k,r in ev['adaptive'].items():
            m=r['metrics']
            lines.append(f"| {r['threshold']:.2f} | {pct(r['exit_fraction'])} | {pct(m['mean_fg_dice'])} | {pct(m['regions']['tumor']['dice'])} | {fmt(r['encoder_speedup_vs_arm0'])}× | {fmt(r['ideal_oracle_speedup_vs_arm0'])}× |")
    if 'router40' in v:
        a=v['router40']
        lines+=['','| 40 例细网格路由审计 | 零训练召回 % | 训练后召回 % | 变化 pp |','|---|---:|---:|---:|']
        for s,title in [('tumor_boundary','1.15–5 mm 边界'),('small_tumor','≤4 cm 肿瘤'),('all_tumor','全部肿瘤'),('cyst','囊肿')]:
            lines.append(f"| {title} | {pct(a['zero_training_pooled'][s])} | {pct(a['three_pass_pooled'][s]['recall'])} | {fmt(a['delta_percentage_points'][s])} |")
        lines.append(f"\n路由器参数 {a['router_parameter_count']} 个。按三个自适应回合的目标体素数汇总；每回合选 1,536 个细网格位置。")
    record('complete-'+str(arm),lines)


def final_summary():
    rows=[]
    for f in ('stage1_arm0.json','stage1_arm2_shallow8.json','stage1_arm1_phaseode.json','stage1_arm3_amr.json'):
        p=DEST/f
        if not p.is_file():
            return
        v=json.loads(p.read_text()); arm=v['arm']; ev=v['evaluation']
        for d,s in ev['depths'].items():
            rows.append((arm,d,s,ev['timing']))
    base=next(r for r in rows if r[0]==0)[2]['metrics']
    lines=['## 四臂比较','','下表使用同一 fold 0 的 98 例终点评估。差值为相对 Arm 0 的百分点差。单种子与单折限定了本轮的推断范围。','',
           '| 臂与深度 | Mean FG % | Δ FG pp | Tumor % | Δ Tumor pp | 边界召回 % | Δ 边界 pp | 单窗加速 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,d,s,dt in rows:
        m=s['metrics']; tumor=m['regions']['tumor']['dice']
        lines.append(f"| Arm {a} {d} | {pct(m['mean_fg_dice'])} | {pct(m['mean_fg_dice']-base['mean_fg_dice'])} | {pct(tumor)} | {pct(tumor-base['regions']['tumor']['dice'])} | {pct(m['boundary_recall'])} | {pct(m['boundary_recall']-base['boundary_recall'])} | {fmt(s['encoder_speedup_vs_arm0'])}× |")
    shallow=next(r[2]['metrics'] for r in rows if r[0]==2)
    full=next(r[2]['metrics'] for r in rows if r[0]==1 and r[1]=='L16')
    amr=next(r for r in rows if r[0]==3)
    dif=100*(full['mean_fg_dice']-shallow['mean_fg_dice']); tum=100*(full['regions']['tumor']['dice']-shallow['regions']['tumor']['dice'])
    lines.extend(['',f"与同 8 个预训练块的 Arm 2 相比，Arm 1 满深度的 Mean FG 差 {dif:+.2f} pp、Tumor Dice 差 {tum:+.2f} pp。该差值同时包含循环展开、无标签自对齐与弹性训练的影响。"])
    rat=amr[3].get('val_wall_speedup_vs_arm0')
    if rat is not None:
        lines+=['',f"在匹配的验证设备及协议下，Arm 3 相对 Arm 0 的 98 例端到端加速为 {rat:.2f}×。"]
    record('matrix-complete',lines)


def receive(cmd):
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=None,text=True,encoding='utf-8') as proc:
        for line in proc.stdout:
            event=json.loads(line)
            k=event['kind']
            if k=='online':
                online(event)
                print(f"Arm {event['arm']} epoch {event['epoch']}, online mean FG={pct(event['validation']['mean_patch_pooled_fg_dice'])}%",flush=True)
            elif k=='augmentation':
                a=event['arm']
                measurements=event['measurements']
                text='；'.join(f"{name} 中位 {val['median_ms']:.3f} ms、p95 {val['p95_ms']:.3f} ms" for name,val in measurements.items())
                record(f'augmentation-{a}',[f"Arm {a} 实际训练批 B8 的 GPU 增强耗时（更新 10–19）为 {text}。"])
                print('AUGMENT',a,text,flush=True)
            elif k=='align_milestone':
                milestone(event);print('Alignment milestone',event['step'],flush=True)
            elif k=='artifact':
                name=event['name'];v=event['value']
                if name not in FILES:
                    raise ValueError(name)
                p=DEST/name;tmp=p.with_suffix('.json.partial')
                tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
                os.replace(tmp,p);section(name,v);print('SYNCED',name,flush=True)
            else:
                p=event.get('progress') or {}
                print(event['phase'],event['status'],p.get('step',p.get('completed_cases',p.get('optimizer_step',''))),
                      event.get('error') or '',flush=True)
                if event['status']=='complete':
                    final_summary()
                    return 'complete'
                if event['status']=='interrupted':
                    return 'interrupted'
        code=proc.wait()
        return 'disconnected'


if __name__=='__main__':
    while True:
        result=receive(sys.argv[1:])
        if result in ('complete','interrupted'):
            break
        time.sleep(8)
