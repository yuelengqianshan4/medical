from binding import *
q={'status':'complete','phase':'done','uuid':CARDS[1][0],'pid':100,'child':101}
r=dict(gpu_uuid=CARDS[1][0],arm='H_6x2_clean_NoMem',dataset='KiTS23',status='done',epoch=150,steps=37500)
free=lambda _:False
assert queue_permission(q,r,free)['allowed']
for row in (dict(q,status='stopped'),dict(q,status='running'),dict(q,phase='seg'),dict(q,child=None)):
    assert not queue_permission(row,r,free)['allowed']
for row in (dict(r,status='training'),dict(r,steps=5000),dict(r,arm='H_6x2_clean')):
    assert not queue_permission(q,row,free)['allowed']
for pid in [100,101]:
    assert not queue_permission(q,r,lambda p:p==pid)['allowed']
g=dict(other_compute_pids=[],used_mib=14,temp_c=35,util=0)
assert available(g) and not available(dict(g,other_compute_pids=[303]))
print('guard test passed',queue_check(),flush=True)
