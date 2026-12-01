"""DOTA-v1.0（我们的 1024 切片）上的第二族检测器：PKINet-t + Oriented R-CNN。

只做覆盖，不改结构：继承 PKINet 官方 dotav1 配置，替换数据路径与训练长度。
用途：给 PEAR+RoK 提供"换一个检测器族（两阶段 anchor-based）"的证据。
"""
_base_ = '/data1/wzh26/code/PKINet/configs/pkinet/pkinet-t_fpn_o-rcnn_dotav1-ss_le90.py'

_root = '/data1/wzh26/data/DOTA_v1_mmrotate/'
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(ann_file=_root + 'trainval/annfiles_v1/',
               img_prefix=_root + 'trainval/images_png/'),
    val=dict(ann_file=_root + 'val/annfiles_v1/',
             img_prefix=_root + 'val/images_png/'),
    test=dict(ann_file=_root + 'val/images_png/',
              img_prefix=_root + 'val/images_png/'),
)

# 单卡训练：把 schedule_30e 缩短到 12 epoch，学习率按 batch 缩放
runner = dict(type='EpochBasedRunner', max_epochs=12)
evaluation = dict(interval=3, metric='mAP')
checkpoint_config = dict(interval=3, max_keep_ckpts=3)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
work_dir = '/data1/wzh26/code_obb/work_dirs/dota_orcnn_pkinet_t'
optimizer = dict(type='SGD', lr=0.005, momentum=0.9, weight_decay=0.0001)
lr_config = dict(policy='step', warmup='linear', warmup_iters=500,
                 warmup_ratio=0.001, step=[8, 11])
