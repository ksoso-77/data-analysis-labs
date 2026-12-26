# 数据分析方法四次实验

每个目录对应一次作业。使用 Python 3.12，在相应目录执行 `python -m pip install -r requirements.txt`。课程数据保留在桌面的第一次、第二次、第三次和第四次文件夹中，预测结果写入各目录下的 run 文件夹。

|实验|运行顺序|
|---|---|
|01 逻辑回归|logistic.py|
|02 KNN 与手写神经网络|knn_ann.py|
|03 长尾图像分类|encode.py → prompts.py → image.py，search.py 用于参数比较|
|04 变压器油温预测|oil.py → plot.py|

前两次需要本地第二次实验的核对标签。第三、四次使用课程提供的压缩包。第三次另需安装 torch 和 Pillow。

在第三次目录下载 OpenAI 官方模型和词表，按下述文件名保存，运行 python encode.py 和 python prompts.py，然后回基础环境运行 python image.py。程序检查模型 SHA256，校验值为模型网址中最后一层目录名。

- large.pt https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt
- bpe.gz https://openaipublic.azureedge.net/clip/bpe_simple_vocab_16e6.txt.gz
- 词表 SHA256 为 924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a
- 模型出处 https://github.com/openai/CLIP

