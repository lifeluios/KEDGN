# ====== 基础设置 ======
randomness = dict(seed=1, deterministic=False)
default_scope = 'mmpretrain'

# ====== 数据相关 ======
# 你的数据组织建议：
# data/P12data/
#   ├─ processed_data/PTdict_list.npy
#   ├─ processed_data/arr_outcomes.npy
#   └─ splits/phy12_split1.npy
data_root = 'data/P12data'
split_index = 1
num_classes = 2

max_seq_len = 215
batch_size = 64
num_workers = 1

train_pipeline = [
    dict(type='TimeSeriesNormalize'),
    dict(type='TimeSeriesPaddings', max_length=max_seq_len, mode='pre'),
    dict(type='TSPackInputs', input_key='arr'),
]
test_pipeline = [
    dict(type='TimeSeriesNormalize'),
    dict(type='TimeSeriesPaddings', max_length=max_seq_len, mode='pre'),
    dict(type='TSPackInputs', input_key='arr'),
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='P12Dataset',
        data_root=data_root,
        ann_file='processed_data/arr_outcomes.npy',
        split_index=split_index,
        split_mode='train',
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='P12Dataset',
        data_root=data_root,
        ann_file='processed_data/arr_outcomes.npy',
        split_index=split_index,
        split_mode='val',
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='P12Dataset',
        data_root=data_root,
        ann_file='processed_data/arr_outcomes.npy',
        split_index=split_index,
        split_mode='test',
        pipeline=test_pipeline,
    ),
)

val_evaluator = dict(
    type='MultiClassPRF1AUCMetric',
    average='macro',
    nan_to_num=0.0
)
test_evaluator = val_evaluator

# ====== 模型 ======
# 输入 arr 是 36 维，PackInputs 后拼上 time => 37 维，最后一维作为 time
# var_embed 吃前 36 维，time_embed 吃最后 1 维（时间索引）
embed_dim = 4
hidden_size = 64
num_layers = 1

model = dict(
    type='Baseline',
    time_embed=dict(
        type='TimeEmbeding',
        max_time=3000,     # P12 时间单位为分钟,48h≈2880,留 120 余量
        embed_dim=embed_dim
    ),
    var_embed=dict(
        type='VarEmbeding',
        var_num=36,
        embed_dim=4
    ),
    backbone=dict(
        type='IndependGRU',
        input_size=embed_dim * 2,
        hidden_size=hidden_size,
        num_layers=num_layers,
        batch_first=True
    ),
    head=dict(
        type='TSLinearClsHead',
        hidden_dim=38 * hidden_size,
        num_classes=num_classes
    ),
    static_input_size=5,
    extended_static_input_size=9,
    hidden_size=hidden_size
)

# ====== 训练策略 ======
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=1e-3, weight_decay=1e-4),
    clip_grad=dict(max_norm=1.0)
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', T_max=50, by_epoch=True, begin=0, end=50),
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=50, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ====== 默认 hooks ======
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=20),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='multi_cls/f1-score',
        rule='greater',
        max_keep_ckpts=3
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='VisualizationHook', enable=False),
)

# ====== 运行环境 ======
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
)

log_level = 'INFO'
load_from = None
resume = False