from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocess import preprocess_arabic


def build_baseline(
    class_weight=None,
    random_state: int = 42,
) -> Pipeline:
    """Build an Arabic text classification pipeline."""

    vectorizer = TfidfVectorizer(
        preprocessor=preprocess_arabic, #Use the custom Arabic preprocessing function
        analyzer="char", #Use character-level n-grams for feature extraction
        ngram_range=(3, 5), #Capture short and longer patterns
        min_df=2, #Ignore features appearing in only one training document
        max_features=100_000, #Limit the number of features to 100,000
        sublinear_tf=True, #[TF=1+ln({count}] Use sublinear term frequency scaling (Reduce the influence of repeated terms) This prevents highly repeated patterns from dominating the representation.
        norm="l2", #Use L2 normalization to scale feature vectors
    )

    classifier = LogisticRegression(
        C=1.0, #Inverse of regularization strength. Smaller values specify stronger regularization.
        max_iter=1000, #Maximum number of iterations for the solver to converge. Increased to 1000 to ensure convergence.
        class_weight=class_weight, #Use the provided class weights to handle class imbalance. If None, all classes are treated equally.
        solver="lbfgs", # Multinomial optimization: Use the 'lbfgs' solver, which is efficient for small datasets and supports L2 regularization.
        random_state=random_state, #Set the random seed for reproducibility of results
    )

    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier),
    ])

    return pipeline