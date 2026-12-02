"""Unified local inference base types for illama chat."""


class LocalInferenceError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class LocalStore:
    """The standalone app exposes only this PC; chat/provider stores stay separate."""
    def all(self, kind):
        return []

    def get(self, kind, ident):
        raise LocalInferenceError("이 앱의 로컬 실행 관리에서는 이 PC만 지원합니다.", 404)


class LocalInference:
    """Legacy symbol kept for import compatibility; unified_inference.UnifiedLocalInference is active."""
    def __init__(self, *args, **kwargs):
        raise LocalInferenceError("로컬 실행기는 illama 통합 컨트롤러(UnifiedLocalInference)로 통합되었습니다.")
