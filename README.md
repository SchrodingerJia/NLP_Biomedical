# Word Representation in Biomedical Domain

## 项目背景
本项目旨在探索生物医学领域的词表示方法。通过解析生物医学文本数据（如CORD-19数据集），应用不同的分词技术（如NLTK、BPE），并构建多种词表示模型（如N-gram、Skip-gram、BERT MLM），最终对生成的词向量进行可视化与分析。详细结果阐述参考 `Final_Report.pptx` 。

## 研究目标
1. 解析生物医学文本数据，提取标题和摘要。
2. 实现并比较多种分词方法（Python split、NLTK、BPE）。
3. 构建不同的词表示模型（N-gram语言模型、Skip-gram with Negative Sampling、基于BERT的上下文词表示）。
4. 使用t-SNE对词向量进行可视化，并分析生物医学实体之间的语义关系。

## 研究方法
1. **数据解析**：从CORD-19数据集的metadata.csv中提取标题和摘要。
2. **分词**：
   - 使用Python内置的split()方法。
   - 使用NLTK进行分词。
   - 使用预训练的BERT分词器。
   - 训练自定义的BPE分词器。
3. **词表示**：
   - N-gram语言模型：基于共现矩阵和SVD分解生成词向量。
   - Skip-gram with Negative Sampling：使用Word2Vec实现。
   - 上下文词表示：基于BERT的Masked Language Model（MLM）进行微调。
4. **探索与分析**：
   - 使用t-SNE对词向量降维可视化。
   - 分析特定生物医学实体（如coronavirus）的共现词和语义相似词。

## 项目结构
```
final/
├── README.md                             # 项目说明文档
├── Final_Report.pptx                     # 项目成果报告
├── main.py                               # 主程序入口
├── requirements.txt                      # 依赖包列表
├── data/                                 # 数据目录
│   ├── metadata.csv                      # 原始数据（需手动下载）
│   ├── titles_abstracts.txt              # 解析后的文本
│   └── data_parser.py                    # 数据解析脚本
├── models/                               # 模型目录
│   ├── biomedical_bpe.json               # 自定义BPE模型
│   ├── bert_lora_finetuned/              # 微调的BERT模型
│   └── bert_lora_finetuned_embeddings.pt # BERT词嵌入
├── output/                               # 输出目录
│   ├── nlkt_tokenized.txt                # NLTK分词结果
│   ├── bert_tokenized.txt                # BERT分词结果
│   ├── bpe_tokenized.txt                 # BPE分词结果
│   ├── cooccurrence_words.xlsx           # 共现词结果
│   └── semantic_similar_words.xlsx       # 语义相似词结果
├── src/                                  # 源代码目录
│   ├── tokenization/                     # 分词模块
│   │   ├── split_tokenizer.py
│   │   ├── nltk_tokenizer.py
│   │   ├── bpe_tokenizer.py
│   │   └── custom_bpe_tokenizer.py
│   ├── representations/                  # 词表示模块
│   │   ├── ngram_lm.py
│   │   ├── skipgram_ns.py
│   │   └── bert_mlm.py
│   └── exploration/                      # 探索分析模块
│       ├── tsne_visualization.py
│       ├── bme_tsne_visualization.py
│       ├── cooccurrence_analysis.py
│       └── semantic_similarity.py
└── logs/                                 # 训练日志目录
```

## 使用方法
1. 安装依赖：`pip install -r requirements.txt`
2. 下载CORD-19数据集中的metadata.csv文件，放置于`data/`目录下。
3. 运行主程序：`python main.py`

## 实验结果
- 成功解析了CORD-19数据集的标题和摘要。
- 实现了四种分词方法，并比较了它们的效率与适用性。
- 构建了三种词表示模型，生成了高质量的词向量。
- 通过t-SNE可视化展示了词向量的聚类效果，生物医学实体能够按类别聚集。
- 分析了与"coronavirus"相关的共现词和语义相似词，结果符合生物医学领域的常识。

## 结论
本项目系统性地实现了生物医学领域的词表示流程。实验表明，基于深度学习的词表示方法（如BERT）能够生成上下文相关的词向量，在生物医学文本分析中具有优势。同时，传统的词表示方法（如Skip-gram）在计算效率和可解释性方面仍有其价值。可视化分析进一步验证了词向量能够捕捉生物医学实体之间的语义关系。

## 依赖包
详见requirements.txt文件。