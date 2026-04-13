import csv

def parse_metadata():
    with open(r"../data/metadata.csv", encoding='utf-8') as f_in:
        reader = csv.DictReader(f_in)
        with open('titles_abstracts.txt', 'w', encoding='utf-8') as f_out:
            for row in reader:
                title = row['title'].strip() if row['title'] else " "
                abstract = row['abstract'].strip() if row['abstract'] else " "
                text = f"{title}\n{abstract}\n\n" # 合并标题和摘要
                f_out.write(text) # 写入文件

    print("标题和摘要已成功存入 titles_abstracts.txt 文件！")