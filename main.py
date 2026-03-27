import yaml
from pathlib import Path

from src.data.load_emotion import load_emotion
from src.models.train_roberta import TrainConfig, train
from src.eval.evaluate_suite import evaluate_clean_and_perturbed

def main():
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    data = load_emotion(config["dataset"]["name"])

    model_dir = train(
        dataset=data,
        text_col=config["dataset"]["text_col"],
        label_col=config["dataset"]["label_col"],
        cfg=TrainConfig(
            checkpoint=config["model"]["checkpoint"],
            max_length=config["model"]["max_length"],
            batch_size=config["model"]["batch_size"],
            lr=config["model"]["lr"],
            epochs=config["model"]["epochs"],
            seed=config["seed"],
            output_dir="results/model_roberta_mvp",
        ),
    )

    results_path = "results/run_001.csv"
    results = evaluate_clean_and_perturbed(
        test_dataset=data["test"],
        model_dir=model_dir,
        text_col=config["dataset"]["text_col"],
        label_col=config["dataset"]["label_col"],
        suite_config=config["suite"],
        seed=config["seed"],
        output_path=results_path,
        max_length=config["model"]["max_length"],
    )

    print("Wrote:", results_path)
    for row in results:
        print(row)

if __name__ == "__main__":
    main()
