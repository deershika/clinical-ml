from pathlib import Path
from typing import Optional, Dict, Tuple
import pandas as pd
from pydantic_settings import BaseSettings


class Config(BaseSettings):
    INPUT_DIR: Path = Path("input")
    EXCEL_PASSWORD: Optional[str] = None
    EXCLUDED_FILES: Tuple[str, ...] = (".gitkeep", "data_description.txt", "sample_submission.csv")


cfg = Config()


def main():
    input_files = sorted(cfg.INPUT_DIR.glob("*"))
    print(f"対象ファイル数: {len(input_files)}")
    for input_file in input_files:
        suffix = input_file.suffix.lower()
        if input_file.name in cfg.EXCLUDED_FILES:
            continue
        elif suffix == ".parquet":
            continue        
        elif suffix == ".csv":
            df = pd.read_csv(input_file, encoding="utf-8")
            output_file = cfg.INPUT_DIR / f"{input_file.stem}.parquet"
            df.to_parquet(output_file)
            print(f"{input_file} -> {output_file}")
        elif suffix in (".xlsx", ".xls"):
            sheets = _read_excel_all_sheets(input_file, cfg.EXCEL_PASSWORD)
            if len(sheets) == 1:
                (sheet_name, df), = sheets.items()
                output_file = cfg.INPUT_DIR / f"{input_file.stem}.parquet"
                df.to_parquet(output_file)
                print(f"{sheet_name} -> {output_file}")
            else:
                for sheet_name, df in sheets.items():
                    safe = _sanitize_sheet_name(sheet_name)
                    output_file = cfg.INPUT_DIR / f"{input_file.stem}_{safe}.parquet"
                    df.to_parquet(output_file)
                    print(f"{sheet_name} (sheet: {safe}) -> {output_file}")
        else:
            print(f"未対応拡張子: {input_file.name}")


def _sanitize_sheet_name(name: str) -> str:
    bad = ['/', '\\', ':', '*', '?', '"', '<', '>', '|']
    for ch in bad:
        name = name.replace(ch, "_")
    return name.strip() or "Sheet"


def _read_excel_all_sheets(path: Path, password: Optional[str]) -> Dict[str, pd.DataFrame]:
    read_kwargs = {"sheet_name": None}
    if password:
        read_kwargs["password"] = password
    try:
        return pd.read_excel(path, **read_kwargs)
    except Exception as e:
        if password:
            raise RuntimeError(f"Excelの読み込みに失敗した（パスワード指定）: {path.name}: {e}")
        raise RuntimeError(
            f"Excelの読み込みに失敗した: {path.name}: {e}"
        )


if __name__ == "__main__":
    main()
