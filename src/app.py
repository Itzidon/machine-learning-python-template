"""
WeLoveReviews: Sentiment Analysis Pipeline
Inferencia de producción - Carga única del modelo, procesamiento por lotes
"""

import pandas as pd
import numpy as np
from pathlib import Path
from transformers import pipeline
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuración del modelo
MODEL_ID = 'nlptown/bert-base-multilingual-uncased-sentiment'
MODEL_REVISION = '8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d'
BATCH_SIZE = 32

# Rutas
DATA_RAW = Path('data/raw/reviews.csv')
DATA_PROCESSED = Path('data/processed/reviews_with_sentiment.csv')
DATA_PROCESSED.parent.mkdir(parents=True, exist_ok=True)

# Variable global para el pipeline (cargado una sola vez)
sentiment_pipeline = None


def load_model():
    """Cargar modelo BERT multilingüe una única vez"""
    global sentiment_pipeline
    
    if sentiment_pipeline is not None:
        logger.info("Modelo ya cargado en memoria")
        return sentiment_pipeline
    
    logger.info(f"Cargando modelo: {MODEL_ID}@{MODEL_REVISION}")
    try:
        sentiment_pipeline = pipeline(
            'sentiment-analysis',
            model=MODEL_ID,
            revision=MODEL_REVISION
        )
        logger.info("✓ Modelo cargado exitosamente")
        return sentiment_pipeline
    except Exception as e:
        logger.error(f"Error al cargar modelo: {e}")
        raise


def load_data(filepath):
    """Cargar dataset de reseñas"""
    logger.info(f"Cargando dataset: {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Dataset cargado: {len(df)} reseñas, {df.shape[1]} columnas")
    return df


def validate_data(df):
    """Validar integridad del dataset"""
    logger.info("Validando dataset...")
    
    # Verificar columnas requeridas
    required_cols = ['review_id', 'rating', 'review_text']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}")
    
    # Verificar ratings en rango válido
    if not (df['rating'].between(1, 5).all()):
        raise ValueError("Ratings fuera del rango 1-5")
    
    # Verificar IDs únicos
    if df['review_id'].duplicated().any():
        raise ValueError("IDs duplicados en dataset")
    
    # Verificar textos no nulos
    if df['review_text'].isnull().any():
        raise ValueError("Textos de reseña nulos")
    
    logger.info(f"✓ Validación completada: {len(df)} reseñas válidas")


def infer_sentiment(texts, pipeline_obj, batch_size=BATCH_SIZE):
    """
    Inferencia por lotes
    
    Args:
        texts: Lista de textos a clasificar
        pipeline_obj: Pipeline de transformers cargado
        batch_size: Tamaño de lote
        
    Returns:
        Lista de predicciones [{'label': str, 'score': float}, ...]
    """
    logger.info(f"Inferencia por lotes: {len(texts)} textos, batch_size={batch_size}")
    
    predictions = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_preds = pipeline_obj(batch)
        predictions.extend(batch_preds)
        
        if (i // batch_size + 1) % 5 == 0:
            logger.info(f"  Procesadas {i + len(batch)}/{len(texts)} reseñas")
    
    logger.info(f"✓ Inferencia completada: {len(predictions)} predicciones")
    return predictions


def map_predictions(label):
    rating = int(label.split()[0])
    if rating not in range(1, 6):
        raise ValueError(f"Prediccion invalida: {label}")
    return rating


def process_reviews(df, predictions):
    """
    Procesar predicciones y crear dataframe con resultados
    
    Args:
        df: Dataframe original con reseñas
        predictions: Lista de predicciones del modelo
        
    Returns:
        Dataframe con columnas adicionales de sentimiento
    """
    logger.info("Procesando predicciones...")
    
    result_df = df.copy()
    
    # Extraer etiquetas y scores
    result_df['pred_label'] = [p['label'].lower() for p in predictions]
    result_df['pred_score'] = [p['score'] for p in predictions]
    
    # Mapear a ratings
    result_df['pred_rating'] = result_df['pred_label'].map(map_predictions)
    result_df['pred_label'] = result_df['pred_rating'].map({
        1: 'negative',
        2: 'negative',
        3: 'neutral',
        4: 'positive',
        5: 'positive'
    })

    assert len(result_df) == 500
    assert result_df['pred_rating'].between(1, 5).all()
    assert result_df['pred_label'].notna().all()

    
    # Crear etiqueta real desde ratings numéricos
    def rating_to_label(r):
        if r in [1, 2]:
            return 'negative'
        elif r == 3:
            return 'neutral'
        else:
            return 'positive'
    
    result_df['real_label'] = result_df['rating'].map(rating_to_label)
    
    logger.info("✓ Predicciones procesadas")
    return result_df


def compute_metrics(df):
    """Calcular métricas de desempeño"""
    logger.info("Calculando métricas...")
    
    # Métricas generales
    real_mean = df['rating'].mean()
    pred_mean = df['pred_rating'].mean()
    conf_mean = df['pred_score'].mean()
    
    # Falsos negativos: rating 4-5, predicción negativa
    false_negatives = len(df[(df['rating'] >= 4) & (df['pred_label'] == 'negative')])
    
    # Baja confianza (<0.5) = potencial desajuste de dominio
    low_confidence = (df['pred_score'] < 0.5).sum()
    
    metrics = {
        'total_reviews': len(df),
        'real_rating_mean': round(real_mean, 2),
        'pred_rating_mean': round(pred_mean, 2),
        'confidence_mean': round(conf_mean, 3),
        'false_negatives_count': false_negatives,
        'false_negatives_pct': round((false_negatives / len(df)) * 100, 2),
        'low_confidence_count': low_confidence,
        'low_confidence_pct': round((low_confidence / len(df)) * 100, 2)
    }
    
    return metrics


def save_results(df, output_path):
    """Guardar resultados a CSV"""
    logger.info(f"Guardando resultados: {output_path}")
    
    # Seleccionar columnas para exportar
    export_cols = [
        'review_id', 'rating', 'review_text',
        'pred_label', 'pred_rating', 'pred_score',
        'real_label'
    ]
    
    output_df = df[export_cols].copy()
    output_df.to_csv(output_path, index=False)
    
    logger.info(f"✓ Archivo guardado: {output_path}")
    logger.info(f"  Total de filas: {len(output_df)}")
    
    return output_path


def run_pipeline():
    """Ejecutar pipeline completo de sentimiento"""
    logger.info("=" * 60)
    logger.info("INICIANDO PIPELINE DE ANÁLISIS DE SENTIMIENTO")
    logger.info("=" * 60)
    
    try:
        # Paso 1: Validar que exista dataset
        if not DATA_RAW.exists():
            raise FileNotFoundError(f"Dataset no encontrado: {DATA_RAW}")
        
        # Paso 2: Cargar datos
        df = load_data(DATA_RAW)
        
        # Paso 3: Validar datos
        validate_data(df)
        
        # Paso 4: Cargar modelo (una sola vez)
        pipeline_obj = load_model()
        
        # Paso 5: Inferencia por lotes
        predictions = infer_sentiment(df['review_text'].tolist(), pipeline_obj)
        
        # Paso 6: Procesar predicciones
        result_df = process_reviews(df, predictions)
        
        # Paso 7: Calcular métricas
        metrics = compute_metrics(result_df)
        
        # Paso 8: Guardar resultados
        save_results(result_df, DATA_PROCESSED)
        
        # Paso 9: Resumen
        logger.info("=" * 60)
        logger.info("RESUMEN DE RESULTADOS")
        logger.info("=" * 60)
        logger.info(f"Total de reseñas: {metrics['total_reviews']}")
        logger.info(f"Rating real promedio: {metrics['real_rating_mean']}★")
        logger.info(f"Rating predicho promedio: {metrics['pred_rating_mean']}★")
        logger.info(f"Confianza promedio: {metrics['confidence_mean']}")
        logger.info(f"Falsos negativos: {metrics['false_negatives_count']} ({metrics['false_negatives_pct']}%)")
        logger.info(f"Baja confianza (<0.5): {metrics['low_confidence_count']} ({metrics['low_confidence_pct']}%)")
        logger.info("=" * 60)
        logger.info("✓ PIPELINE COMPLETADO EXITOSAMENTE")
        logger.info("=" * 60)
        
        return result_df, metrics
        
    except Exception as e:
        logger.error(f"Error en pipeline: {e}")
        raise


if __name__ == "__main__":
    result_df, metrics = run_pipeline()
