"""DOTA-v1.0（我们的 1024 切片）上的第二族检测器：Oriented R-CNN + ResNet50-FPN。

继承 PKINet 仓库里的官方 oriented_rcnn_r50_fpn_1x_dota_le90，仅替换数据路径/主机本地的
数据根与训练长度，不改结构。用途：给 PEAR+RoK 提供"不同族（两阶段 R-CNN）"证据。
"""
_base_ = '/data1/wzh26/code/PKINet/configs/oriented_rcnn/oriented_rcnn_r50_fpn_1x_dota_le90.py'

_root = '/tmp/dota_mmrotate/'
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=6,
    train=dict(ann_file=_root + 'trainval/annfiles_v1/',
               img_prefix=_root + 'trainval/images_png/'),
    val=dict(ann_file=_root + 'val/annfiles_v1/',
             img_prefix=_root + 'val/images_png/'),
    test=dict(ann_file=_root + 'val/images_png/',
              img_prefix=_root + 'val/images_png/'),
)
runner = dict(type='EpochBasedRunner', max_epochs=6)
evaluation = dict(interval=2, metric='mAP')
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
work_dir = '/data1/wzh26/code_obb/work_dirs/dota_orcnn_r50'
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001)
lr_config = dict(policy='step', warmup='linear', warmup_iters=500,
                 warmup_ratio=0.001, step=[4, 5])
