#!/usr/bin/env python3
"""
Adiciona a coluna 'path' ao CSV do ChestX-ray14.

Ideia simples: percorre cada pasta images_* procurando os arquivos .png e
guarda num dicionario {nome_do_arquivo: caminho_relativo}. Depois, para cada
linha do CSV, basta procurar o 'Image Index' nesse dicionario para saber em
qual pasta (e caminho) o arquivo esta.

Uso:
    python addPathColCSV.py /caminho/nih -c Data_Entry_2017.csv -o index.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


def build_file_index(root: Path):
    """Varre todas as pastas images_* e retorna um dicionario
    {nome_do_arquivo: caminho_relativo_a_root}."""
    index = {}

    print("--- varrendo pastas ---", file=sys.stderr)
    #root.glob lista tudo dentro de root com o nome que esta ali
    for folder in sorted(root.glob("images_*")):
        if not folder.is_dir():
            continue

        pngs = list(folder.rglob("*.png"))
        if not pngs:
            print(f"aviso: {folder.name} nao tem .png, ignorando", file=sys.stderr)
            continue

        for png in pngs:
            if png.name in index:
                # mesmo nome em duas pastas: mantem a primeira e avisa
                print(f"aviso: '{png.name}' repetido em {folder.name}, "
                      f"mantendo ocorrencia em {index[png.name]}", file=sys.stderr)
                continue
            index[png.name] = png.relative_to(root).as_posix()

        print(f"  {folder.name:<12} {len(pngs):>6} imagens", file=sys.stderr)

    if not index:
        sys.exit(f"erro: nenhuma pasta images_* com imagens em {root}")

    # print("?")
    return index


def main():
    #Realiza o parsing automatico do que eh passado via CLI

    # argumentos com  "-" são opcionais
    #argumentos sem isso são obrigatorios e posicionais
    #default so eh usado se nao for passado nada
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="raiz com as pastas images_*")
    ap.add_argument("-c", "--csv", type=Path, default=Path("../datasets/nihChest/Data_Entry_2017.csv"))
    ap.add_argument("-o", "--out", type=Path, default=Path("../datasets/nihChest/adaptedNih.csv"))
    args = ap.parse_args()  #esse args pode ser posteriormente utilizado o nome atribuido para acessar os dados parseados

    file_index = build_file_index(args.root)

    print(len(file_index))
    print(args.csv)
    df = pd.read_csv(args.csv)
    if "Image Index" not in df.columns:
        sys.exit("erro: coluna 'Image Index' ausente no CSV")

    # 'path' = caminho completo do arquivo; 'source_folder' = so o nome da pasta
    df["path"] = df["Image Index"].map(file_index)
    df["source_folder"] = df["path"].str.split("/").str[0]

    missing = df["path"].isna()
    if missing.any():
        print(f"\naviso: {missing.sum()} linha(s) sem arquivo correspondente, "
              f"ex: {df.loc[missing, 'Image Index'].head().tolist()}", file=sys.stderr)
    else:
        print(f"\nok: todas as {len(df)} linhas tem arquivo correspondente", file=sys.stderr)

    df.to_csv(args.out, index=False)
    print(f"escrito: {args.out}", file=sys.stderr)
    print(df["source_folder"].value_counts(dropna=False).sort_index().to_string(),
          file=sys.stderr)


if __name__ == "__main__":
    main()
