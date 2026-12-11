"""
Datos realistas basados en MovieLens (ml-latest-small) para permitir desarrollo
y demostración inmediata del dashboard mientras Cristian y Juan Manuel integran
los módulos reales en `src/models/`.
"""
from typing import List, Dict, Any

ALL_GENRES: List[str] = [
    "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Horror",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War"
]

MOCK_MOVIES: List[Dict[str, Any]] = [
    {
        "movieId": 318, "tmdbId": 278, "title": "The Shawshank Redemption", "year": 1994,
        "genres": ["Crime", "Drama"], "avg_rating": 4.43, "vote_count": 317,
        "synopsis": "Un banquero injustamente condenado construye una amistad inquebrantable y un plan de esperanza dentro de prisión."
    },
    {
        "movieId": 2959, "tmdbId": 550, "title": "Fight Club", "year": 1999,
        "genres": ["Action", "Crime", "Drama", "Thriller"], "avg_rating": 4.27, "vote_count": 218,
        "synopsis": "Un empleado insomne y un carismático fabricante de jabón fundan un club clandestino que se sale de control."
    },
    {
        "movieId": 2571, "tmdbId": 603, "title": "The Matrix", "year": 1999,
        "genres": ["Action", "Sci-Fi", "Thriller"], "avg_rating": 4.19, "vote_count": 278,
        "synopsis": "Un programador descubre que la realidad percibida es una simulación controlada por máquinas inteligentes."
    },
    {
        "movieId": 79132, "tmdbId": 27205, "title": "Inception", "year": 2010,
        "genres": ["Action", "Crime", "Drama", "Mystery", "Sci-Fi", "Thriller"], "avg_rating": 4.07, "vote_count": 143,
        "synopsis": "Un ladrón especializado en infiltrarse en los sueños acepta el reto imposible de implantar una idea en el subconsciente."
    },
    {
        "movieId": 109487, "tmdbId": 157336, "title": "Interstellar", "year": 2014,
        "genres": ["Sci-Fi", "Drama", "Adventure"], "avg_rating": 3.99, "vote_count": 136,
        "synopsis": "Un equipo de exploradores viaja a través de un agujero de gusano en busca de un nuevo hogar habitable para la humanidad."
    },
    {
        "movieId": 58559, "tmdbId": 155, "title": "The Dark Knight", "year": 2008,
        "genres": ["Action", "Crime", "Drama", "Thriller"], "avg_rating": 4.24, "vote_count": 149,
        "synopsis": "Batman enfrenta su mayor prueba psicológica y moral cuando el Joker desata el caos en Ciudad Gótica."
    },
    {
        "movieId": 296, "tmdbId": 680, "title": "Pulp Fiction", "year": 1994,
        "genres": ["Comedy", "Crime", "Drama", "Thriller"], "avg_rating": 4.20, "vote_count": 307,
        "synopsis": "Historias entrelazadas de sicarios, un boxeador y delincuentes se cruzan en Los Ángeles con humor negro e ingenio."
    },
    {
        "movieId": 356, "tmdbId": 13, "title": "Forrest Gump", "year": 1994,
        "genres": ["Comedy", "Drama", "Romance", "War"], "avg_rating": 4.16, "vote_count": 329,
        "synopsis": "Un hombre de gran corazón presencia y transforma accidentalmente momentos decisivos de la historia contemporánea."
    },
    {
        "movieId": 1, "tmdbId": 862, "title": "Toy Story", "year": 1995,
        "genres": ["Adventure", "Animation", "Children", "Comedy", "Fantasy"], "avg_rating": 3.92, "vote_count": 215,
        "synopsis": "Un vaquero de juguete ve amenazada su posición como favorito cuando un moderno guardián espacial llega a la habitación."
    },
    {
        "movieId": 4993, "tmdbId": 120, "title": "The Lord of the Rings: The Fellowship of the Ring", "year": 2001,
        "genres": ["Adventure", "Fantasy", "Action"], "avg_rating": 4.11, "vote_count": 198,
        "synopsis": "Un joven hobbit hereda un anillo ancestral y lidera una compañía para destruirlo antes de que caiga en manos oscuras."
    },
    {
        "movieId": 260, "tmdbId": 11, "title": "Star Wars: Episode IV - A New Hope", "year": 1977,
        "genres": ["Action", "Adventure", "Sci-Fi"], "avg_rating": 4.23, "vote_count": 251,
        "synopsis": "Un granjero galáctico se une a la rebelión para rescatar a una princesa y destruir la estación espacial del Imperio."
    },
    {
        "movieId": 593, "tmdbId": 274, "title": "The Silence of the Lambs", "year": 1991,
        "genres": ["Crime", "Horror", "Thriller"], "avg_rating": 4.16, "vote_count": 279,
        "synopsis": "Una joven agente del FBI recurre a un brillante y peligroso psiquiatra encarcelado para atrapar a un asesino serial."
    },
    {
        "movieId": 4226, "tmdbId": 77, "title": "Memento", "year": 2000,
        "genres": ["Mystery", "Thriller"], "avg_rating": 4.12, "vote_count": 159,
        "synopsis": "Un hombre con pérdida de memoria a corto plazo utiliza notas y fotografías para reconstruir el misterio que persigue."
    },
    {
        "movieId": 5618, "tmdbId": 129, "title": "Spirited Away", "year": 2001,
        "genres": ["Adventure", "Animation", "Fantasy"], "avg_rating": 4.16, "vote_count": 124,
        "synopsis": "Una niña queda atrapada en un mundo mágico de espíritus y debe encontrar el valor para liberar a sus padres."
    },
    {
        "movieId": 60069, "tmdbId": 10681, "title": "WALL·E", "year": 2008,
        "genres": ["Adventure", "Animation", "Children", "Romance", "Sci-Fi"], "avg_rating": 4.06, "vote_count": 104,
        "synopsis": "Un pequeño robot recolector de residuos emprende una odisea espacial que determinará el futuro de la humanidad."
    },
    {
        "movieId": 858, "tmdbId": 238, "title": "The Godfather", "year": 1972,
        "genres": ["Crime", "Drama"], "avg_rating": 4.29, "vote_count": 192,
        "synopsis": "El patriarca de una poderosa dinastía traslada el control de su imperio clandestino a su hijo más reticente."
    },
    {
        "movieId": 480, "tmdbId": 329, "title": "Jurassic Park", "year": 1993,
        "genres": ["Action", "Adventure", "Sci-Fi", "Thriller"], "avg_rating": 3.75, "vote_count": 238,
        "synopsis": "Un parque temático con dinosaurios clonados sufre una falla de seguridad crítica durante su primera visita de inspección."
    },
    {
        "movieId": 4973, "tmdbId": 194, "title": "Amélie", "year": 2001,
        "genres": ["Comedy", "Romance"], "avg_rating": 4.18, "vote_count": 120,
        "synopsis": "Una camarera parisina decide transformar en secreto la vida de quienes la rodean mientras busca su propia felicidad."
    },
    {
        "movieId": 7361, "tmdbId": 38, "title": "Eternal Sunshine of the Spotless Mind", "year": 2004,
        "genres": ["Drama", "Romance", "Sci-Fi"], "avg_rating": 4.16, "vote_count": 131,
        "synopsis": "Tras una ruptura dolorosa, una pareja se somete a un procedimiento experimental para borrar sus recuerdos mutuos."
    },
    {
        "movieId": 47, "tmdbId": 807, "title": "Se7en", "year": 1995,
        "genres": ["Crime", "Mystery", "Thriller"], "avg_rating": 3.98, "vote_count": 203,
        "synopsis": "Dos detectives de personalidades opuestas investigan una serie de crímenes meticulosamente planeados."
    },
    {
        "movieId": 68954, "tmdbId": 14160, "title": "Up", "year": 2009,
        "genres": ["Adventure", "Animation", "Children", "Drama"], "avg_rating": 4.01, "vote_count": 105,
        "synopsis": "Un anciano ata miles de globos a su casa para cumplir el viaje soñado a Sudamérica acompañado de un joven explorador."
    },
    {
        "movieId": 3578, "tmdbId": 98, "title": "Gladiator", "year": 2000,
        "genres": ["Action", "Adventure", "Drama"], "avg_rating": 3.94, "vote_count": 170,
        "synopsis": "Un general romano traicionado sobrevive como gladiador y regresa a Roma decidido a restaurar el honor y la justicia."
    },
    {
        "movieId": 112852, "tmdbId": 118340, "title": "Guardians of the Galaxy", "year": 2014,
        "genres": ["Action", "Adventure", "Sci-Fi", "Comedy"], "avg_rating": 4.05, "vote_count": 118,
        "synopsis": "Un grupo improbable de forajidos espaciales une fuerzas para proteger un artefacto capaz de destruir planetas."
    },
    {
        "movieId": 122904, "tmdbId": 293660, "title": "Deadpool", "year": 2016,
        "genres": ["Action", "Adventure", "Comedy", "Sci-Fi"], "avg_rating": 3.84, "vote_count": 96,
        "synopsis": "Un exagente con factor de curación acelerado y humor irreverente persigue al responsable de su transformación."
    },
]


def get_mock_probabilistic_summary() -> Dict[str, Any]:
    """Resumen completo de Unidad 2 (Estadística Descriptiva, Distribución, Hipótesis, Red Bayesiana)."""
    return {
        "source_mode": "mock_demo",
        "dataset_info": {
            "name": "MovieLens (ml-latest-small)",
            "total_movies": 9708,
            "total_ratings": 100836,
            "total_users": 610,
            "sparsity_pct": 98.30
        },
        "descriptive_stats": {
            "mean_rating": 3.50,
            "median_rating": 3.50,
            "mode_rating": 4.00,
            "std_rating": 1.04,
            "iqr_rating": 1.00,
            "min_rating": 0.50,
            "max_rating": 5.00,
            "prob_rating_ge_4": 0.482
        },
        "rating_distribution": {
            "labels": ["0.5", "1.0", "1.5", "2.0", "2.5", "3.0", "3.5", "4.0", "4.5", "5.0"],
            "observed_counts": [1370, 2811, 1791, 7551, 5550, 20047, 13136, 26818, 8551, 13211],
            "normal_pdf_scaled": [620, 1650, 3810, 7620, 12980, 18420, 21750, 21240, 17280, 11720]
        },
        "hypothesis_test": {
            "title": "Prueba t de Student (Dos Muestras Independientes)",
            "question": "¿Las películas con alta interacción (≥ 50 votos) obtienen una calificación promedio significativamente mayor que las de baja interacción?",
            "h0": "H₀: μ_populares = μ_nicho (no existe diferencia estadísticamente significativa)",
            "h1": "H₁: μ_populares ≠ μ_nicho (sí existe diferencia significativa en la calificación)",
            "t_statistic": 24.83,
            "p_value": 0.000001,
            "alpha": 0.05,
            "reject_h0": True,
            "mean_group_a": 3.81,
            "mean_group_b": 3.24,
            "decision_summary": "Se rechaza H₀ (p < 0.05). Existe evidencia estadística sólida de que las películas con mayor volumen de reseñas presentan calificaciones más altas, lo cual confirma la existencia de sesgo de popularidad."
        },
        "chi_square_test": {
            "title": "Prueba Chi-Cuadrado de Independencia",
            "question": "¿El género principal influye de manera dependiente en que una película sea clasificada como 'Éxito' (rating ≥ 4.0)?",
            "chi2_stat": 412.64,
            "p_value": 0.000001,
            "reject_h0": True,
            "decision_summary": "Dependencia confirmada (p < 0.05): el género es una variable discriminante válida para alimentar la Red Bayesiana y el árbol de decisión."
        },
        "bayesian_network_dag": {
            "nodes": ["Género", "Década", "Popularidad", "Afinidad Usuario", "Alta Calificación (≥4.0)"],
            "edges": [
                {"from": "Género", "to": "Popularidad"},
                {"from": "Década", "to": "Popularidad"},
                {"from": "Género", "to": "Alta Calificación (≥4.0)"},
                {"from": "Popularidad", "to": "Alta Calificación (≥4.0)"},
                {"from": "Afinidad Usuario", "to": "Alta Calificación (≥4.0)"}
            ]
        },
        "genre_avg_ratings": [
            {"genre": "Documentary", "avg": 3.80, "count": 440},
            {"genre": "War", "avg": 3.81, "count": 382},
            {"genre": "Crime", "avg": 3.66, "count": 1199},
            {"genre": "Drama", "avg": 3.66, "count": 4361},
            {"genre": "Mystery", "avg": 3.63, "count": 573},
            {"genre": "Animation", "avg": 3.63, "count": 611},
            {"genre": "Sci-Fi", "avg": 3.46, "count": 980},
            {"genre": "Thriller", "avg": 3.49, "count": 1894},
            {"genre": "Action", "avg": 3.45, "count": 1828},
            {"genre": "Comedy", "avg": 3.38, "count": 3756},
            {"genre": "Horror", "avg": 3.26, "count": 978}
        ]
    }


def get_mock_evaluation_metrics() -> Dict[str, Any]:
    """Métricas de evaluación ML (Ranking Top-K, Regresión y Matriz de Confusión)."""
    return {
        "source_mode": "mock_demo",
        "ranking_comparison": {
            "labels": ["Precision@10", "Recall@10", "Hit Rate@10", "Cobertura Catálogo"],
            "baseline_popularity": [0.42, 0.28, 0.61, 0.14],
            "content_based": [0.64, 0.51, 0.78, 0.58],
            "knn_cosine": [0.76, 0.63, 0.87, 0.72]
        },
        "regression_metrics": {
            "rmse": 0.84,
            "mae": 0.65,
            "r2_score": 0.71,
            "baseline_rmse": 1.09
        },
        "confusion_matrix": {
            "labels": ["No Recomendada (<4.0)", "Recomendada (≥4.0)"],
            "matrix": [[1420, 280], [215, 1685]],  # [[TN, FP], [FN, TP]]
            "tn": 1420,
            "fp": 280,
            "fn": 215,
            "tp": 1685,
            "accuracy": 0.8625,
            "precision": 0.8575,
            "recall": 0.8868,
            "f1_score": 0.8719
        },
        "model_notes": {
            "best_recommender": "KNN con Similitud Coseno (k=15, matriz normalizada)",
            "best_classifier": "Árbol de Decisión (max_depth=5, criterio Gini)",
            "best_regressor": "Regresión Lineal Múltiple (géneros + popularidad + año)"
        }
    }
