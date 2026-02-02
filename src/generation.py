"""

synthesizes responses from retrieved knowledge contexts.
implements a 'Verify and Regenerate' loop to ensure response factuality and grounding.

Core Responsibilities:
1. **Response Synthesis**: Generating answers from multi-source contexts.
2. **Fact-Checking**: Dual-mode verification (Knowledge-Base and LLM-based).
3. **Self-Correction**: Iterative refinement when hallucinations or low confidence are detected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional, Callable, Any, Tuple
import logging
import re
import json
import numpy as np

try:
    from langchain_core.language_models.chat_models import BaseChatModel
except Exception:
    BaseChatModel = None

from src.logger import logger
from src.utils import call_llm

@dataclass
class GenerationConfig:
    """
    Configuration for LLM response generation and validation.
    """
    system_prompt: str = (
        "You are an expert RAG assistant. Answer the user's question STRICTLY using the provided context. "
        "If the answer is not in the context, say you don't know. "
        "Provide a direct, concise answer with clean citations in the format [1], [2] referencing the context snippets."
    )
    max_output_tokens: int = 1024
    temperature: float = 0.0
    max_attempts: int = 2 
    verify_threshold: float = 0.7  # Score required for a response to be 'accepted'

@dataclass
class GenerationResult:
    """
    Structured output of the generation pipeline.
    """
    text: str
    used_contexts: List[Dict]
    verified: bool
    verification_report: Dict[str, Any]


_sentence_split_re = re.compile(r"(?<=\.)\s+|(?<=\?)\s+|(?<=!)\s+")

def extract_claims_from_text(text: str, min_len: int = 30) -> List[str]:
    """
    Extracts atomic claims from a generated response for individual verification.
    
    Heuristic: Segments text into sentences and filters for descriptive length.
    """
    sents = [s.strip() for s in _sentence_split_re.split(text) if s.strip()]
    claims = [s for s in sents if len(s) >= min_len]
    if not claims and sents:
        return sents[: min(2, len(sents))]
    return claims


def kb_verify_claim(
    claim: str,
    kb_retriever: Callable[[str, int], List[Dict]],
    top_k: int = 3,
    support_threshold: float = 0.2,
) -> Tuple[bool, List[Dict]]:
    """
    Verifies a specific claim against the static Knowledge Base via similarity search.
    
    Returns:
        (bool, list): (is_supported, list of evidence passages)
    """
    try:
        supports = kb_retriever(claim, top_k)
    except Exception as e:
        logger.debug("kb_retriever failed: %s", e)
        return False, []

    out = []
    for p in supports or []:
        t = p.get("text") if isinstance(p, dict) else str(p)
        s = p.get("score", None) if isinstance(p, dict) else None
        out.append({"text": t, "score": s, "meta": p.get("metadata") if isinstance(p, dict) else None})

    # Confidence check: Similarity score comparison
    for p in out:
        if p["score"] is not None:
            try:
                if float(p["score"]) >= support_threshold:
                    return True, out
            except Exception: pass

    # Heuristic check: Semantic overlap (Fallback)
    claim_words = set(re.findall(r"\w{4,}", claim.lower()))
    for p in out:
        pw = set(re.findall(r"\w{4,}", p["text"].lower()))
        if not claim_words: continue
        overlap = len(claim_words & pw) / max(1, len(claim_words))
        if overlap > 0.4:
            return True, out

    return False, out


def model_verify_claim(
    claim: str,
    context_text: str,
    verifier_llm: BaseChatModel,
    prompt_template: Optional[str] = None,
) -> Tuple[float, str]:
    """
    Performs 'Self-Correction' verification using a separate LLM judge.
    
    Evaluates how well the provided retrieval context supports the generated claim.
    """
    if prompt_template is None:
        prompt_template = (
            "Given the following CONTEXT, rate how well the CONTEXT supports the CLAIM from 0.0 to 1.0.\n\n"
            "CONTEXT:\n{context}\n\nCLAIM:\n{claim}\n\n"
            "Return a JSON object: {{\"score\": <float between 0 and 1>, \"explain\": \"short explanation\"}}"
        )
    prompt = prompt_template.format(claim=claim, context=context_text)
    resp = call_llm(verifier_llm, prompt)
    
    try:
        obj = json.loads(resp)
        score = float(obj.get("score", 0.0))
        explanation = str(obj.get("explain", ""))
        return max(0.0, min(1.0, score)), explanation
    except Exception:
        # Robust fallback: extract numeric scores from unstructured text
        m = re.findall(r"[0-9]*\.?[0-9]+", resp)
        if m:
            try:
                s = float(m[0])
                return max(0.0, min(1.0, s)), resp
            except Exception: pass
    return 0.0, resp


class Generator:
    """
    Engine for creating retrieval-augmented syntheses.
    
    Supports integrated verification pipelines to mitigate hallucinations.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        config: Optional[GenerationConfig] = None,
        verifier_model: Optional[BaseChatModel] = None,
        kb_retriever: Optional[Callable[[str, int], List[Dict]]] = None,
    ):
        if not isinstance(llm, BaseChatModel):
            raise TypeError("llm must be an instance of BaseChatModel")
        self.llm = llm
        self.verifier_model = verifier_model or llm
        self.kb_retriever = kb_retriever
        self.config = config or GenerationConfig()

    def _build_prompt(self, query: str, contexts: List[Dict], history: Optional[List[Dict[str, str]]] = None, instructions: Optional[str] = None) -> str:
        """Constructs a structured RAG prompt with history and instructions."""
        system = self.config.system_prompt.strip()
        sb = [system, "\n\n---CONTEXT BEGIN---\n"]
        for i, c in enumerate(contexts):
            index = i + 1
            text = c.get("text") or c.get("page_content") or c.get("content") or ""
            sb.append(f"[{index}] {text}\n")
        sb.append("\n---CONTEXT END---\n")

        if history:
            sb.append("\n---CONVERSATION HISTORY BEGIN---")
            for h in history:
                role = h.get("role", "user").upper()
                content = h.get("content", "")
                sb.append(f"{role}: {content}")
            sb.append("---CONVERSATION HISTORY END---\n")

        if instructions:
            sb.append(f"\nINSTRUCTIONS:\n{instructions}\n")
        sb.append(f"\nUSER QUERY:\n{query}\n")
        sb.append("\nAnswer concisely and cite supporting context using numeric indices like [1] or [1, 2].")
        return "\n".join(sb)

    def generate_once(self, query: str, contexts: List[Dict], history: Optional[List[Dict[str, str]]] = None, instructions: Optional[str] = None) -> GenerationResult:
        """Performs a single inference pass."""
        prompt = self._build_prompt(query, contexts, history, instructions)
        text = call_llm(self.llm, prompt)
        return GenerationResult(text=text, used_contexts=contexts, verified=True, verification_report={})

    def verify_answer(
        self, gen_text: str, contexts: List[Dict], kb_support_threshold: float = 0.2, model_threshold: float = 0.65
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Deep-checks the answer by verifying individual claims against context.
        """
        claims = extract_claims_from_text(gen_text)
        claims_report = []
        scores = []
        combined_context_text = "\n\n".join([c.get("text") or c.get("page_content") or "" for c in contexts])

        for claim in claims:
            kb_supported, kb_evidence = False, []
            if self.kb_retriever:
                try:
                    kb_supported, kb_evidence = kb_verify_claim(claim, self.kb_retriever, support_threshold=kb_support_threshold)
                except Exception: pass

            model_score, explanation = model_verify_claim(claim, combined_context_text, self.verifier_model)
            supported = kb_supported or (model_score >= model_threshold)
            scores.append(float(model_score))
            claims_report.append({
                "claim": claim,
                "kb_supported": bool(kb_supported),
                "kb_evidence": kb_evidence,
                "model_score": float(model_score),
                "model_explain": explanation,
                "supported": bool(supported),
            })

        overall_score = float(np.mean(scores)) if scores else 0.0
        verified = overall_score >= self.config.verify_threshold and all(c["supported"] for c in claims_report) if claims_report else (overall_score >= self.config.verify_threshold)

        return bool(verified), {"claims": claims_report, "overall_score": overall_score}

    def generate_with_verification(
        self,
        query: str,
        contexts: List[Dict],
        history: Optional[List[Dict[str, str]]] = None,
        instructions: Optional[str] = None,
    ) -> Optional[GenerationResult]:
        """
        Executes the 'Verify-and-Refine' loop.
        
        If a response fails verification, the engine analyzes the failure,
        updates instructions, and attempts an iterative improvement.
        """
        attempt = 0
        last_result: Optional[GenerationResult] = None

        while attempt < max(1, self.config.max_attempts):
            attempt += 1
            result = self.generate_once(query, contexts, history, instructions)
            verified, report = self.verify_answer(result.text, contexts)
            
            result.verified = verified
            result.verification_report = report
            last_result = result
            
            if verified:
                return result
            
            # Low-confidence detected: Update prompt with verifier feedback
            refinement = self._make_refinement_instructions(report)
            instructions = (instructions or "") + "\n\n" + refinement
            logger.info(f"Self-correction loop triggered at attempt {attempt}")
            
        return last_result

    def _make_refinement_instructions(self, report: Dict[str, Any]) -> str:
        """Converts verification failure into actionable LLM instructions."""
        claims = report.get("claims", [])
        unsupported = [c for c in claims if not c.get("supported")]
        if not unsupported: return "No refinements suggested."
        
        lines = [
            "CRITICAL REVISION NEEDED: The previous answer contained unsupported claims.",
            "Please: Re-check the following claims against the provided context snippets.",
            "If the context does not support these, remove them or correct them."
        ]
        for c in unsupported:
            lines.append(f"- Weakly Supported Claim: {c.get('claim')[:150]}")
        return "\n".join(lines)


class GenerationPipeline:
    """
    Standard interface for the synthesis stage of the RAG pipeline.
    """
    def __init__(self, generator: Generator):
        self.generator = generator

    def run(self, query: str, contexts: List[Dict], history: Optional[List[Dict[str, str]]] = None, instructions: Optional[str] = None) -> GenerationResult:
        """Executes full generation flow including verification."""
        return self.generator.generate_with_verification(query, contexts, history, instructions)

