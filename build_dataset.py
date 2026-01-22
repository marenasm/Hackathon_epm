import pandas as pd
import numpy as np
from datetime import datetime

# =================== LOADERS ===================

def load_balances(path):
    df = pd.read_csv(path, sep=",")
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    posibles = ["codigo_valvula_referencia", "cod_valvula", "codigo_valvula"]
    col_valvula = None
    for c in posibles:
        if c in df.columns:
            col_valvula = c
            break
    if col_valvula is None:
        raise ValueError(f"ERROR: No encuentro columna de código de válvula. Columnas disponibles: {df.columns}")
    df = df.rename(columns={col_valvula: "codigo_valvula_referencia"})
    for col in ["lectura_inicial", "fecha_lectura_final"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], dayfirst=True, errors="coerce")
    df["periodo_facturacion"] = pd.to_datetime(df["periodo_facturacion"], dayfirst=True, errors="coerce")
    return df

def load_sensor(path):
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    required = ["codigo_valvula_referencia", "presion", "temperatura", "kpt", "volumen_corregido", "fecha", "hora"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"ERROR: Falta columna '{col}' en sensor")
    df["timestamp"] = pd.to_datetime(df["fecha"] + " " + df["hora"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    return df

def load_users(path):
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df["periodo"] = pd.to_datetime(df["periodo"], dayfirst=True, errors="coerce")
    return df

def load_equipos(path):
    df = pd.read_csv(path, sep=";", encoding="latin1")
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df["fecha_instalacion"] = pd.to_datetime(df["fecha_instalacion"], dayfirst=True, errors="coerce")
    df["fecha_retiro"] = pd.to_datetime(df["fecha_retiro/traslado"], dayfirst=True, errors="coerce")
    return df

# =================== FEATURES ===================

def compute_hourly_features(df):
    """
    Promedio mensual por hora.
    - Para 'volumen_corregido': sumar primero todos los minutos de la hora por día y luego promediar los días.
    - Para las demás columnas: promedio simple por hora.
    """
    df = df.copy()
    df.loc[:, "date"] = df["timestamp"].dt.date
    df.loc[:, "hour"] = df["timestamp"].dt.hour
    feats = {}
    
    for col in ["presion", "temperatura", "kpt"]:
        hourly_mean = df.groupby("hour")[col].mean()
        for h in range(24):
            feats[f"{col}_hora_{str(h).zfill(2)}"] = hourly_mean.get(h, np.nan)
    
    # Volumen corregido: sumar minutos primero, luego promedio diario
    hourly_totals = df.groupby(["date", "hour"])["volumen_corregido"].sum().reset_index()
    monthly_hourly = hourly_totals.groupby("hour")["volumen_corregido"].mean()
    for h in range(24):
        feats[f"volumen_corregido_hora_{str(h).zfill(2)}"] = monthly_hourly.get(h, np.nan)
    
    return feats


def compute_weekday_features(df):
    """
    Promedio mensual por día de la semana.
    - Para 'volumen_corregido': sumar primero todos los minutos del día y luego promediar los días.
    - Para las demás columnas: promedio simple por día de la semana.
    """
    df = df.copy()
    df.loc[:, "date"] = df["timestamp"].dt.date
    df.loc[:, "weekday"] = df["timestamp"].dt.weekday
    names = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
    feats = {}
    
    for col in ["presion", "temperatura", "kpt"]:
        weekday_mean = df.groupby("weekday")[col].mean()
        for d in range(7):
            feats[f"{col}_dia_{names[d]}"] = weekday_mean.get(d, np.nan)
    
    # Volumen corregido: sumar minutos primero, luego promedio diario
    daily_totals = df.groupby(["date", "weekday"])["volumen_corregido"].sum().reset_index()
    monthly_weekday = daily_totals.groupby("weekday")["volumen_corregido"].mean()
    for d in range(7):
        feats[f"volumen_corregido_dia_{names[d]}"] = monthly_weekday.get(d, np.nan)
    
    return feats


def compute_user_features(df_user):
    if df_user.empty:
        return {
            "user_n_usuarios": 0,
            "user_consumo_total": 0,
            "user_pres_mediana": np.nan,
            "user_pres_min": np.nan,
            "user_pres_max": np.nan,
            "user_pres_std": np.nan,
            "user_kpt_mediana": np.nan,
            "user_kpt_min": np.nan,
            "user_kpt_max": np.nan,
            "user_kpt_std": np.nan
        }
    pres = df_user["presion_sistema"].astype(float)
    kpt = df_user["kpt_sistema"].astype(float)
    cons = df_user["consumo"].astype(float)
    return {
        "user_n_usuarios": len(df_user),
        "user_consumo_total": cons.sum(),
        "user_pres_mediana": pres.median(),
        "user_pres_min": pres.min(),
        "user_pres_max": pres.max(),
        "user_pres_std": pres.std(),
        "user_kpt_mediana": kpt.median(),
        "user_kpt_min": kpt.min(),
        "user_kpt_max": kpt.max(),
        "user_kpt_std": kpt.std(),
    }

def valvula_activa(periodo, valvula, df_sensores):
    """
    Determina si la válvula estaba activa en el periodo:
    - Si hay datos de sensores para esa válvula en el mismo mes del periodo, se considera activa.
    - Si no hay datos, se considera inactiva.
    """
    df_valvula_mes = df_sensores[
        (df_sensores["codigo_valvula_referencia"] == valvula) &
        (df_sensores["timestamp"].dt.to_period("M") == periodo.to_period("M"))
    ]
    return int(not df_valvula_mes.empty)

# =================== PIPELINE ===================

def procesar_valvulas(df_balances, df_usuarios, df_equipos, df_sensores):
    registros = []

    # Identificamos todos los periodos de facturación posibles
    ultimo_periodo = max(df_balances["periodo_facturacion"].max(),
                     df_usuarios["periodo"].max())
    periodos = pd.date_range(df_balances["periodo_facturacion"].min(),
                         ultimo_periodo, freq="MS")
    
    for valvula in df_balances["codigo_valvula_referencia"].unique():
        for periodo in periodos:
            row_balance = df_balances[
                (df_balances["codigo_valvula_referencia"] == valvula) &
                (df_balances["periodo_facturacion"] == periodo)
            ]
            row_balance = row_balance.iloc[0] if not row_balance.empty else None

            activa = valvula_activa(periodo, valvula, df_sensores)

            # Usuarios
            df_user = df_usuarios[
                (df_usuarios["codigo_valvula_referencia"] == valvula) &
                (df_usuarios["periodo"] == periodo)
            ]
            user_feats = compute_user_features(df_user)

            # Sensores
            df_mes = df_sensores[
                (df_sensores["codigo_valvula_referencia"] == valvula) &
                (df_sensores["timestamp"].dt.to_period("M") == periodo.to_period("M"))
            ]
            if activa and not df_mes.empty:
                hourly = compute_hourly_features(df_mes)
                weekday = compute_weekday_features(df_mes)
            else:
                hourly = {f"{col}_hora_{str(h).zfill(2)}": np.nan
                          for col in ["presion","temperatura","kpt","volumen_corregido"] for h in range(24)}
                weekday = {f"{col}_dia_{d}": np.nan
                           for col in ["presion","temperatura","kpt","volumen_corregido"]
                           for d in ["lunes","martes","miercoles","jueves","viernes","sabado","domingo"]}

            # Balance
            diferencia_perdidas = abs(row_balance.get("diferencia_perdidas", np.nan)) if row_balance is not None else np.nan
            indice_perdidas = abs(row_balance.get("indice_perdidas", np.nan)) if row_balance is not None else np.nan

            fila_out = {
                "valvula": valvula,
                "periodo_facturacion": periodo,
                "valvula_activa": activa,
                "presion_promedio": row_balance.get("presion_promedio_mes", np.nan) if activa and row_balance is not None else np.nan,
                "temperatura_promedio": row_balance.get("temperatura_promedio_mes", np.nan) if activa and row_balance is not None else np.nan,
                "factor_correccion": row_balance.get("factor_correccion_promedio_mes", np.nan) if activa and row_balance is not None else np.nan,
                "entrada_medida_mes": row_balance.get("entrada_volumen_medido_mes", np.nan) if activa and row_balance is not None else np.nan,
                "salida_facturada_mes": row_balance.get("salida_consumo_facturado_mes", np.nan) if activa and row_balance is not None else np.nan,
                "diferencia_perdidas": diferencia_perdidas if activa else np.nan,
                "indice_perdidas": indice_perdidas if activa else np.nan
            }

            fila_out.update(user_feats)
            fila_out.update(hourly)
            fila_out.update(weekday)
            registros.append(fila_out)

    return pd.DataFrame(registros)

# =================== MAIN ===================

if __name__ == "__main__":
    balances = load_balances("data/Balances/VALVULA_1.csv")
    sensores = load_sensor("data/Variables_macromedicion/VALVULA_1.csv")
    usuarios = load_users("data/Variables_Usuarios/VALVULA_1.csv")
    equipos = load_equipos("data/Datos_Entrada.csv")

    df_final = procesar_valvulas(balances, usuarios, equipos, sensores)
    df_final.to_csv("dataset_final.csv", index=False)
    print("✔ Dataset generado: dataset_final.csv")
