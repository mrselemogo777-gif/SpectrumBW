"""Train the HTRU2 pulsar/RFI Random Forest and save models/pulsar_rfi_rf.joblib."""

from pathlib import Path

from core.ml_classifier import load_htru2, train_and_save_classifier

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "raw" / "HTRU_2.csv"
MODEL = ROOT / "models" / "pulsar_rfi_rf.joblib"


def main():
    print(f"Loading {CSV}")
    df = load_htru2(CSV)
    print(f"  rows={len(df)}  labels={df['target'].value_counts().to_dict()}")

    print("Training Random Forest (5-fold stratified CV)...")
    result = train_and_save_classifier(df, model_out_path=MODEL)

    print("\nResults:")
    for k, v in result.items():
        print(f"  {k}: {v}")

    print(f"\nArtifact size: {MODEL.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
