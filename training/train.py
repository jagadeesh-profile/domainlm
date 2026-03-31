import os
import mlflow
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer
from config import TrainingConfig


def train(cfg: TrainingConfig):
    mlflow.set_experiment(cfg.experiment_name)

    with mlflow.start_run(run_name=cfg.run_name):
        mlflow.log_params({
            "model_id": cfg.model_id,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "epochs": cfg.num_epochs,
            "batch_size": cfg.per_device_batch_size,
            "learning_rate": cfg.learning_rate,
        })

        print(f"Loading model: {cfg.model_id}")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id,
            load_in_4bit=True,
            device_map="auto"
        )

        lora_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        dataset = load_dataset("json", data_files=cfg.train_data_path, split="train")

        training_args = TrainingArguments(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.per_device_batch_size,
            gradient_accumulation_steps=4,
            learning_rate=cfg.learning_rate,
            fp16=True,
            logging_steps=10,
            save_strategy="epoch",
            report_to="none"
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            args=training_args,
            max_seq_length=2048,
        )

        trainer.train()

        adapter_path = os.path.join(cfg.output_dir, "final_adapter")
        trainer.save_model(adapter_path)
        mlflow.log_artifact(adapter_path)
        print(f"Adapter saved to: {adapter_path}")


if __name__ == "__main__":
    cfg = TrainingConfig()
    train(cfg)
