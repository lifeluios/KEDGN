# ====== P12 EmbedGRU 配置 ======
# 基于原论文 KEDGN 的 basic_baseline 消融版本
# 只使用 GRU + Value Encoder + Type Embedding，无图结构、无PLM

# ====== 自定义模块导入 ======
custom_imports = dict(
    imports=['mmx.models.encoders.value_encoder'],
    allow_failed_imports=False,
)

# ====== 基础设置 ======
randomness = dict(seed=1, deterministic=False)
default_scope = 'mmpretrain'

# ====== 数据相关 ======
data_root = 'data/P12data'
split_index = 1
num_classes = 2

# 原论文参数
max_seq_len = 215
num_variables = 36
batch_size = 256  # 原论文使用256

# ====== 数据加载器 ======
# 使用 KEDGNP12Dataset，它会自动进行 mask_normalize 处理
# 输出 inputs shape: (seq_len, var*2) = (215, 72)，前36是数据，后36是mask

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='KEDGNP12Dataset',
        data_root=data_root,
        split_index=split_index,
        split_mode='train',
        pipeline=[],
    ),
)

val_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='KEDGNP12Dataset',
        data_root=data_root,
        split_index=split_index,
        split_mode='val',
        pipeline=[],
    ),
)

test_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='KEDGNP12Dataset',
        data_root=data_root,
        split_index=split_index,
        split_mode='test',
        pipeline=[],
    ),
)

# ====== 评估器 ======
val_evaluator = dict(
    type='MultiClassPRF1AUCMetric',
    average='macro',
    nan_to_num=0.0
)
test_evaluator = val_evaluator

# ====== 模型 ======
# 原论文 KEDGN 的 basic_baseline 参数
hidden_dim = 12  # 原论文命令行参数
num_layers = 2  # GRU层数

model = dict(
    type='EmbedGRU',
    num_of_variables=num_variables,
    hidden_dim=hidden_dim,
    value_encoder=dict(
        type='Value_Encoder',
        output_dim=hidden_dim,
    ),
    gru=dict(
        type='IndependGRU',
        input_size=hidden_dim,  # value_emb + type_emb 共享维度
        hidden_size=hidden_dim,
        num_layers=num_layers,
        batch_first=True,
    ),
    head=dict(
        type='TSLinearClsHead',
        hidden_dim=num_variables * hidden_dim,  # 36 * 4 = 144
        num_classes=num_classes,
    ),
)

# ====== 训练策略 ======
# 原论文参数
optim_wrapper = dict(
    optimizer=dict(type='Adam', lr=1e-3),
)

# 原论文训练10个epoch
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=10, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ====== 默认 hooks ======
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=10),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='multi_cls/auprc',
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
