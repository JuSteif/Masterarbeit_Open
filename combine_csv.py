import pandas as pd
import os
import json
import re
from pandasql import sqldf

# ---------------------------------------------------------
# 1. KONFIGURATION
# ---------------------------------------------------------

CSV_FILES = [
    "Baseline/results_baseline.csv",
    "DynamicBatching/results_15000_160.csv",
    "DynamicBatching/results_10000_128.csv",
    "DynamicBatching/results_5000_64.csv",
    "DynamicBatching/results_1500_32.csv",
    "Quantisation/results_weight_only_int4.csv",
    "Quantisation/results_weight_only_int8.csv",
    "Quantisation/results_static_float8.csv",
    "Quantisation/results_weight_only_float8.csv",
    "Quantisation/results_quant16.csv",
    "Pruning/results_20_FNN.csv",
    "Pruning/results_2_HA.csv",
    "Pruning/results_30_FNN.csv",
    "Pruning/results_40_FNN.csv",
    "Pruning/results_4_HA.csv",
    "Pruning/results_6_HA.csv",
    "Pruning/results_10_FNN.csv",
    "Pruning/results_15_FNN.csv",
    "Pruning/results_25_FNN.csv",
    "DynamicBatching/results_1500_32_stream.csv",
    "DynamicBatching/results_5000_64_stream.csv",
    "DynamicBatching/results_10000_128_stream.csv",
    "DynamicBatching/results_15000_160_stream.csv",
    "Combined/results_pq_float8_eval.csv",
    "Combined/results_pq_int8_eval.csv",
    "Combined/results_pruned_fp16.csv"
]

JSON_CONFIG_FILE = "analysis.json"
OUTPUT_DIR = "tables/"


# ---------------------------------------------------------
# 2. FUNKTIONEN
# ---------------------------------------------------------

def load_and_combine_data(file_list):
    """
    Liest die Dateien ein und fügt eine 'Name'-Spalte hinzu.
    Generiert den Namen im Format: Ordner/ \linebreak Dateiname
    """
    df_list = []
    print("Starte Einlesen der Dateien...")

    for filepath in file_list:
        if os.path.exists(filepath):
            try:
                # CSV laden
                df = pd.read_csv(filepath)

                # --- FIX: Spalte 'Name' generieren ---
                folder = os.path.dirname(filepath)
                filename = os.path.basename(filepath)
                filename_no_ext = os.path.splitext(filename)[0]

                # Name konstruieren (Ordner + / + linebreak + Dateiname)
                if 'Name' not in df.columns:
                    if folder:
                        # Hier fügen wir \linebreak ein
                        generated_name = f"{folder}/ \\linebreak {filename_no_ext}"
                    else:
                        generated_name = filename_no_ext

                    df['Name'] = generated_name

                df_list.append(df)

                # Für das Log bereinigen
                log_name = df['Name'].iloc[0].replace('\\linebreak', '[LB]')
                print(f" [OK] Geladen: {filepath} -> Name: '{log_name}'")

            except Exception as e:
                print(f" [ERR] Fehler beim Lesen von {filepath}: {e}")
        else:
            print(f" [WARN] Datei nicht gefunden: {filepath}")

    if not df_list:
        print("KEINE Daten geladen. Abbruch.")
        return pd.DataFrame()

    # concat fügt alle zusammen
    combined = pd.concat(df_list, ignore_index=True)
    print(f"\nGesamt-DataFrame erstellt mit {len(combined)} Zeilen.")
    return combined


def save_query_results_as_latex(df, filename, caption, scale=0.45, orientation="hoch"):
    """
    Speichert das Ergebnis einer Query als formatierte LaTeX-Tabelle.
    Ersetzt 'l' Spalte durch 'p{5cm}' und nutzt \linebreak.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, filename)

    if df.empty:
        print(f" [WARN] Ergebnis für {filename} ist leer! Erstelle leere Datei.")
        with open(output_path, "w", encoding='utf-8') as f:
            f.write(f"% Keine Daten gefunden fuer: {caption}\n")
        return

    # LaTeX Tabellen-Body generieren
    latex_body = df.to_latex(index=False, float_format="%.2f", escape=True)

    # --- SCHRITT 1: \linebreak wiederherstellen ---
    # Pandas escaped "\linebreak" zu "\textbackslash linebreak".
    latex_body = latex_body.replace(r"\textbackslash linebreak", r"\linebreak")

    # --- SCHRITT 2: Spaltentyp anpassen ---
    # \linebreak funktioniert nur in 'p' (paragraph) Spalten mit fester Breite,
    # nicht in 'l' (standard linksbündig).
    # Wir suchen nach dem ersten 'l' in der Tabellendefinition und machen daraus ein 'p{5cm}'.
    latex_body = re.sub(r"\\begin\{tabular\}\{l", r"\\begin{tabular}{p{5cm}", latex_body, count=1)

    # Umgebung bestimmen
    if orientation == "quer":
        env_start = "\\begin{sidewaystable}[H]"
        env_end = "\\end{sidewaystable}"
    else:
        env_start = "\\begin{table}[H]"
        env_end = "\\end{table}"

    label_name = f"tab:{filename.replace('.tex', '').replace('_', '-')}"

    latex_content = f"""
{env_start}
    \\centering
    \\caption{{{caption}}}
    \\scalebox{{{scale}}}{{
{latex_body}
    }}
    \\label{{{label_name}}}
{env_end}
"""

    with open(output_path, "w", encoding='utf-8') as f:
        f.write(latex_content)

    print(f" -> Tabelle gespeichert: {output_path} ({orientation})")


# ---------------------------------------------------------
# 3. HAUPTPROGRAMM
# ---------------------------------------------------------

def main():
    # 1. Daten laden
    combined_df = load_and_combine_data(CSV_FILES)

    if combined_df.empty:
        return

    # 2. SQL Environment vorbereiten
    sql_env = {'combined_df': combined_df}
    run_query = lambda q: sqldf(q, sql_env)

    # 3. JSON Konfiguration laden
    if not os.path.exists(JSON_CONFIG_FILE):
        print(f"Fehler: {JSON_CONFIG_FILE} existiert nicht.")
        return

    with open(JSON_CONFIG_FILE, 'r', encoding='utf-8') as f:
        configs = json.load(f)

    print(f"\nVerarbeite {len(configs)} Einträge aus {JSON_CONFIG_FILE}...\n")

    # 4. Queries abarbeiten
    for config in configs:
        try:
            raw_query = config['query']
            description = config['description']
            filename = config['filename']
            scale = config.get('scale', 0.45)
            orientation = config.get('orientation', 'hoch')

            # --- Query Reparatur ---
            final_query = raw_query
            if "FROM" not in final_query.upper():
                if "WHERE" in final_query.upper():
                    final_query = final_query.replace("WHERE", "FROM combined_df WHERE")
                else:
                    final_query = final_query + " FROM combined_df"

            # --- Ausführen ---
            result_df = run_query(final_query)

            # --- Speichern ---
            save_query_results_as_latex(
                df=result_df,
                filename=filename,
                caption=description,
                scale=scale,
                orientation=orientation
            )

        except Exception as e:
            print(f"[ERROR] Fehler bei '{config.get('description', 'Unbekannt')}': {e}")


if __name__ == "__main__":
    main()