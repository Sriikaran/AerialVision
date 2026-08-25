_base_ = [
    'custom_faster_rcnn_swin.py'
]

# Override the loop to iteration-based for exactly 50 iterations
train_cfg = dict(_delete_=True, type='IterBasedTrainLoop', max_iters=50, val_interval=50)

# Checkpointing by iterations
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=50,
        max_keep_ckpts=1
    ),
    logger=dict(type='LoggerHook', interval=10)
)

# Also ensure scheduler is iteration based
param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=10),
    dict(
        type='CosineAnnealingLR',
        T_max=40,
        begin=10,
        end=50,
        by_epoch=False)
]

work_dir = 'experiments/EXP-000_sanity'
