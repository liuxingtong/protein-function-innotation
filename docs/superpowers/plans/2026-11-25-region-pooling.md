# 区域池化对照实施计划

用户已同意优先完善区域特征提取。范围：先实现均值与注意力两个独立配方，ESM/Qwen 冻结、四个提示、关闭 LoRA 与 cycle，沿用旧数据。

- [x] 写失败测试：掩码、空区域、初始化均值、区域替换、冻结范围、注意力梯度。
- [x] 在 modeling.py 集中实现 AttentionRegionPooler；保留均值分支和旧检查点结构。
- [x] 配置及两个 recipe factory 接入；注意定位仍只读完整蛋白，不读目标区域。
- [x] 独立配置/共享启动脚本、案例干预评估，完整测试和文档。

A 只训练 Translator；B 训练池化器和同结构 Translator。池化 score 零初始化，两组 Translator 同种子初始化一致。新数据不使用；所有 GPU 实验留在指定 liuxingtong 共享目录，本轮先完成软件验证。

收尾验证：完整测试 76 passed（8.74 秒）；git diff --check 和 bash -n 通过。独立代码审查未发现阻塞问题。SSH 连接关闭，因此 GPU 实验尚未执行，效果结论待两组实测。
