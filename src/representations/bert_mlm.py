from transformers import BertTokenizer, BertForMaskedLM, Trainer, TrainingArguments
from datasets import Dataset
import torch
from transformers import DataCollatorForLanguageModeling
from peft import get_peft_model, LoraConfig

def train_model():
    """Train BERT MLM model with LoRA."""
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForMaskedLM.from_pretrained("bert-base-uncased")
    lora_config = LoraConfig(
        r=4,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "value"]
    )
    model = get_peft_model(model, lora_config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")
    with open("../data/titles_abstracts.txt", "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    dataset = Dataset.from_dict({"text": lines})
    dataset = dataset.train_test_split(test_size=0.1)
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=256)
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    eval_dataset = eval_dataset.map(tokenize_function, batched=True)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15
    )
    training_args = TrainingArguments(
        output_dir="../models/bert_lora_finetuned",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        logging_dir="../logs",
        logging_steps=500,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    trainer.train()
    model.eval()
    with open("../data/titles_abstracts.txt", "r", encoding="utf-8") as f:
        lines = f.readlines()[:500]
    all_embeddings = []
    for line in lines:
        inputs = tokenizer(line.strip(), return_tensors="pt", truncation=True, padding="max_length", max_length=256)
        with torch.no_grad():
            outputs = model(**inputs)
        embeddings = outputs.logits
        all_embeddings.append(embeddings.squeeze(0))
    print(f"Total embeddings: {len(all_embeddings)}")
    print(f"Single embedding shape: {all_embeddings[0].shape}")
    torch.save(all_embeddings, "../models/bert_lora_finetuned_embeddings.pt")
    print("LoRA fine-tuned token embeddings saved!")
    return all_embeddings