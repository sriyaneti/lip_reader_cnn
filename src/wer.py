"""WER = (S + D + I) / N, corpus-level."""
import jiwer


def wer(refs, hyps) -> float:
    return jiwer.wer([r.upper() for r in refs], [h.upper() for h in hyps])
