"""Question routing over local, run-specific evidence, optionally synthesized by Ollama."""

import os

import httpx
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from ollama import ResponseError
from sklearn.feature_extraction.text import TfidfVectorizer

NAMES = {"cnn": "CNN", "mlp": "MLP", "vit": "Vision Transformer"}


def evidence(run, report):
    ens = run["ensemble"]
    votes = ", ".join(
        f"{NAMES[k]} → {v['digit']} ({v['confidence']:.2%})" for k, v in run["models"].items()
    )
    order = sorted(enumerate(ens["probabilities"]), key=lambda p: -p[1])
    alternative, prob = order[1]
    policy = "review" if run["review"] else "accept"
    changed = [f"{s['angle']}° → {s['digit']}" for s in run["stress"] if s["digit"] != ens["digit"]]
    peaks = []
    for k, heat in run["maps"].items():
        row, col = divmod(heat.index(max(heat)), 14)
        peaks.append(
            f"{NAMES[k]} ({col * 2}, {row * 2})" if max(heat) else f"{NAMES[k]} no positive drop"
        )
    neighbors = run["neighbors"]
    models = report["models"]
    yield (
        "Prediction",
        "predict prediction why number digit result class picked alternative second confidence score confident probability probabilities",
        f"The ensemble picked {ens['digit']} with {ens['confidence']:.2%} confidence. It averages the three temperature-scaled probability vectors with equal weights. The runner-up is {alternative} at {prob:.2%}. Confidence can be misleading on unfamiliar handwriting.",
    )
    yield (
        "Consensus",
        "agree agreement models disagree disagreement vote review uncertain accept decision langgraph threshold",
        f"{ens['agree']} of 3 models support {ens['digit']}. {votes}. LangGraph chose the {policy} path. Acceptance requires unanimity and at least {report['threshold']:.0%} ensemble confidence.",
    )
    yield (
        "Occlusion",
        "where look heatmap map explain attribution focus important region stroke strokes matter pixels part attention matters occlusion",
        "Each model loses the most support for its own prediction when a 5×5 patch is hidden near these (x, y) coordinates from the upper left of the 28×28 input. "
        + ", ".join(peaks)
        + ". Color shows the relative drop in the winning logit within each map.",
    )
    yield (
        "Rotation test",
        "rotate rotation rotated stress test change flip robust stable angle tilt turn",
        f"The ensemble kept its original prediction for {len(run['stress']) - len(changed)} of 7 angles between −45° and +45°. "
        + (
            "Changed predictions include " + ", ".join(changed) + "."
            if changed
            else "No tested rotation changed the winning class."
        ),
    )
    yield (
        "Similar digits",
        "nearest neighbors neighbours similar examples gallery reference match similarity embeddings",
        f"The closest training example is labeled {neighbors[0]['label']} with cosine similarity {neighbors[0]['similarity']:.3f}. The six nearest labels are "
        + ", ".join(str(n["label"]) for n in neighbors)
        + ". We search a gallery of 2,000 CNN embeddings. These examples do not vote.",
    )
    yield (
        "Benchmarks",
        "benchmark test accuracy performance best model errors reliable training trained train dataset mnist validation data",
        "The models trained on 55,000 MNIST images with 5,000 held out for temperature scaling. Accuracy on 10,000 separate test images was "
        + ", ".join(f"{NAMES.get(k, 'ensemble')} {m['accuracy']:.2%}" for k, m in models.items())
        + ". Your sketches may differ from MNIST.",
    )
    clean = report["sweep"]["0"]["90"]
    shifted = report["sweep"]["30"]["90"]
    yield (
        "Review simulator",
        "failure failures incorrect mistakes wrong missed shift risk error cutoff threshold simulator",
        (
            f"At the 90% cutoff with unanimous votes, {clean['errors']} of {clean['accepted']} accepted "
            f"upright digits were incorrect. Rotating every test image +30° raised this to "
            f"{shifted['errors']} of {shifted['accepted']}. Agreement cannot rule out shared mistakes."
        ),
    )
    yield (
        "Architectures",
        "architecture architectures neural network mlp cnn vit transformer perceptron convolutional difference work how",
        "The CNN finds local stroke patterns with two convolutional layers. The MLP processes all 784 pixel values together in two hidden layers. The Vision Transformer splits each image into 16 patches and uses self-attention to relate them. "
        + votes
        + ".",
    )


class EvidenceRetriever(BaseRetriever):
    """Index topic terms so the changing numbers in a run never bias retrieval."""

    entries: list[tuple[str, str, str]]

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        index = vectorizer.fit_transform([terms for _, terms, _ in self.entries])
        scores = (index @ vectorizer.transform([query]).T).toarray().ravel()
        return [
            Document(page_content=self.entries[i][2], metadata={"source": self.entries[i][0]})
            for i in (-scores).argsort()[:2]
            if scores[i] >= max(0.08, scores.max() * 0.55)
        ]


class Assistant:
    def __init__(self):
        self.generator = None
        if model := os.getenv("INKLAB_OLLAMA_MODEL"):
            from langchain_ollama import ChatOllama

            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        (
                            "Explain this digit lab result in at most 90 words using only these observations. "
                            "If the evidence is insufficient, say so. Do not invent numbers.\n{context}"
                        ),
                    ),
                    ("human", "{question}"),
                ]
            )
            self.generator = (
                prompt
                | ChatOllama(
                    model=model, temperature=0, num_predict=180, client_kwargs={"timeout": 25}
                )
                | StrOutputParser()
            )

    def answer(self, question, run, report):
        docs = EvidenceRetriever(entries=list(evidence(run, report))).invoke(question)
        sources = [d.metadata["source"] for d in docs]
        if not docs:
            return {
                "text": "I can answer questions about this prediction, model agreement, heatmaps, rotation, similar digits or benchmark accuracy.",
                "sources": [],
                "mode": "Local retrieval",
            }
        context = "\n\n".join(d.page_content for d in docs)
        mode = "Local retrieval"
        if self.generator is not None:
            try:
                answer = self.generator.invoke({"context": context, "question": question})
                if answer.strip():
                    return {"text": answer, "sources": sources, "mode": "Ollama"}
            except (ConnectionError, httpx.HTTPError, ResponseError, ValueError, TimeoutError):
                mode = "Local retrieval · Ollama unavailable"
        return {"text": context, "sources": sources, "mode": mode}
