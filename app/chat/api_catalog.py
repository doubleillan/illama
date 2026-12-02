"""Provider presets shared by both apps. Secrets and model availability are not catalog data.

Verified against the linked official documentation on 2026-10-18. Conservative
defaults omit optional fields unless the provider documents them. Users can set
exact-model overrides without changing presets or existing saved profiles.
"""


def preset(name, base, env, docs, *, group="직접 제공", protocol="chat", protocols=None,
           discovery="auto", json_mode="prompt", usage=False, thinking="none", note=""):
    return dict(name=name, baseUrl=base, env=env, docs=docs, group=group,
                protocol=protocol, protocols=protocols or [protocol], discovery=discovery,
                jsonMode=json_mode, streamUsage=usage, thinkingStyle=thinking, note=note)


PRESETS = {
    "openai": preset("OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY",
        "https://developers.openai.com/api/docs/guides/migrate-to-responses", protocols=["chat", "responses"], json_mode="schema", usage=True),
    "gemini": preset("Google Gemini", "https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY",
        "https://ai.google.dev/gemini-api/docs", protocol="gemini", json_mode="schema"),
    "anthropic": preset("Anthropic", "https://api.anthropic.com", "ANTHROPIC_API_KEY",
        "https://platform.claude.com/docs/en/api/messages", protocol="anthropic"),
    "openrouter": preset("OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
        "https://openrouter.ai/docs/quickstart", group="중계·추론", json_mode="schema", usage=True,
        note="모델별 지원 기능이 다릅니다. 고급 설정에서 실행 제공업체를 고정할 수 있습니다."),
    "deepseek": preset("DeepSeek", "https://api.deepseek.com", "DEEPSEEK_API_KEY",
        "https://api-docs.deepseek.com/guides/codex", protocols=["chat", "responses"], json_mode="object", thinking="thinking",
        note="일반 API 키를 사용합니다. 생각 모드와 강도는 선택한 모델의 지원값을 지정하십시오."),
    "xai": preset("xAI · Grok", "https://api.x.ai/v1", "XAI_API_KEY",
        "https://docs.x.ai/developers/rest-api-reference/inference/chat-completions", protocol="responses", protocols=["responses", "chat"], json_mode="schema"),
    "qwen": preset("Alibaba Cloud · Qwen", "https://{workspace}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY",
        "https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope", discovery="manual", thinking="enable_thinking",
        note="주소의 {workspace}를 워크스페이스 ID로 바꾸십시오. 리전별 주소·키가 다릅니다. 일반 Model Studio API용입니다."),
    "moonshot": preset("Moonshot AI · Kimi", "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY",
        "https://platform.kimi.ai/docs/overview", protocols=["chat", "responses"], thinking="thinking",
        note="모델마다 생각 모드·강도·temperature 지원값이 다릅니다. 필요하면 모델별 설정으로 지정하십시오."),
    "zai": preset("Z.ai · GLM", "https://api.z.ai/api/paas/v4", "ZAI_API_KEY",
        "https://docs.z.ai/guides/overview/quick-start", discovery="manual", thinking="thinking",
        note="일반 API 주소입니다. Coding Plan은 별도 주소·사용 조건을 확인하십시오."),
    "minimax": preset("MiniMax", "https://api.minimax.io/v1", "MINIMAX_API_KEY",
        "https://platform.minimax.io/docs/api-reference/text-openai-api", discovery="manual",
        note="일반 텍스트 API입니다. M Plan 전용 모델은 계정별 사용 가능 여부를 확인하십시오."),
    "mistral": preset("Mistral AI", "https://api.mistral.ai/v1", "MISTRAL_API_KEY",
        "https://docs.mistral.ai/resources/migration-guides", json_mode="schema"),
    "upstage": preset("Upstage · Solar", "https://api.upstage.ai/v1", "UPSTAGE_API_KEY",
        "https://console.upstage.ai/docs/capabilities/generate/chat", discovery="manual", protocols=["chat", "responses"]),
    "naver": preset("NAVER · CLOVA Studio", "https://clovastudio.stream.ntruss.com/v1/openai", "CLOVA_STUDIO_API_KEY",
        "https://api.ncloud-docs.com/docs/clovastudio-openaicompatibility", discovery="manual", json_mode="schema",
        note="CLOVA Studio 테스트/서비스 API 키를 사용합니다. stream_options는 보내지 않습니다."),
    "groq": preset("Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY",
        "https://console.groq.com/docs/openai", group="중계·추론", usage=True),
    "together": preset("Together AI", "https://api.together.ai/v1", "TOGETHER_API_KEY",
        "https://docs.together.ai/docs/inference/openai-compatibility", group="중계·추론", json_mode="schema", usage=True),
    "fireworks": preset("Fireworks AI", "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY",
        "https://docs.fireworks.ai/tools-sdks/openai-compatibility", group="중계·추론", discovery="manual", json_mode="schema",
        note="모델 페이지의 accounts/.../models/... 형식 ID를 입력하십시오. 관리용 모델 API는 추론 주소와 다릅니다."),
    "deepinfra": preset("DeepInfra", "https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY",
        "https://docs.deepinfra.com/chat/overview", group="중계·추론", json_mode="schema"),
    "cerebras": preset("Cerebras", "https://api.cerebras.ai/v1", "CEREBRAS_API_KEY",
        "https://inference-docs.cerebras.ai/", group="중계·추론"),
    "siliconflow": preset("SiliconFlow", "https://api.siliconflow.com/v1", "SILICONFLOW_API_KEY",
        "https://docs.siliconflow.com/en/userguide/quickstart", group="중계·추론", thinking="enable_thinking",
        note="국제 서비스 주소입니다. 중국 서비스는 해당 계정의 주소·키로 변경하십시오."),
    "huggingface": preset("Hugging Face Inference Providers", "https://router.huggingface.co/v1", "HF_TOKEN",
        "https://huggingface.co/docs/inference-providers/index", group="중계·추론",
        note="Inference Providers 호출 권한이 있는 HF 토큰을 사용하십시오. 모델 ID에 :제공업체를 지정할 수도 있습니다."),
    "nvidia": preset("NVIDIA API Catalog / NIM", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY",
        "https://docs.api.nvidia.com/nim/reference/openai-gpt-oss-120b-infer", group="중계·추론",
        note="채팅을 지원하는 모델 ID를 선택하십시오. 자체 NIM 서버를 쓰는 경우 기본 주소를 변경하십시오."),
    "cohere": preset("Cohere", "https://api.cohere.ai/compatibility/v1", "COHERE_API_KEY",
        "https://docs.cohere.com/docs/compatibility-api", discovery="manual", json_mode="schema"),
    "byteplus": preset("BytePlus ModelArk · Seed", "https://ark.ap-southeast.bytepluses.com/api/v3", "ARK_API_KEY",
        "https://docs.byteplus.com/en/docs/ModelArk/compatible-with-openai-sdk", discovery="manual", thinking="thinking",
        protocols=["chat", "responses"], note="계정에서 사용 가능한 모델 ID 또는 배포 엔드포인트 ID를 입력하십시오."),
    "baidu": preset("Baidu Qianfan", "https://qianfan.baidubce.com/v2", "QIANFAN_API_KEY",
        "https://cloud.baidu.com/doc/qianfan-docs/s/Fm9l6ocai", discovery="manual"),
    "tencent": preset("Tencent TokenHub · Hunyuan", "https://tokenhub-intl.tencentcloudmaas.com/v1", "TENCENT_API_KEY",
        "https://intl.cloud.tencent.com/ind/document/product/1300/79733", discovery="manual",
        note="국제 TokenHub 주소입니다. 중국 TokenHub 또는 기존 Hunyuan 계정은 콘솔에 표시된 주소와 키를 사용하십시오."),
    "azure": preset("Microsoft Azure OpenAI / Foundry", "https://{resource}.openai.azure.com/openai/v1", "AZURE_OPENAI_API_KEY",
        "https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle", group="클라우드·검색", discovery="manual",
        protocols=["chat", "responses"], json_mode="schema", note="{resource}를 리소스 이름으로 바꾸고 모델 ID에 배포 이름을 입력하십시오. API 키 인증을 사용합니다."),
    "bedrock": preset("Amazon Bedrock", "https://bedrock-runtime.{region}.amazonaws.com/openai/v1", "AWS_BEARER_TOKEN_BEDROCK",
        "https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html", group="클라우드·검색", discovery="manual",
        protocols=["chat", "responses"], note="{region}을 AWS 리전으로 바꾸고 Bedrock API 키를 입력하십시오. runtime에는 호환 모델 목록 API가 없습니다. 모델별 지원 프로토콜을 확인하십시오."),
    "vertex": preset("Google Vertex AI", "https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/endpoints/openapi", "GOOGLE_ACCESS_TOKEN",
        "https://docs.cloud.google.com/vertex-ai/generative-ai/docs/samples/generativeaionvertexai-gemini-chat-completions-non-streaming",
        group="클라우드·검색", discovery="manual", note="{project}·{region}을 교체하십시오. OAuth 액세스 토큰 또는 Google ADC 인증을 사용합니다. 모델 ID 예: google/모델명."),
    "perplexity": preset("Perplexity Agent API", "https://api.perplexity.ai/v1", "PERPLEXITY_API_KEY",
        "https://docs.perplexity.ai/docs/agent-api/openai-compatibility", group="클라우드·검색", protocol="perplexity", discovery="manual",
        note="Agent API의 모델 ID를 입력하십시오. 검색은 별도 선택이며 반환된 출처는 일반 답변에 함께 저장됩니다."),
    "openai-compatible": preset("OpenAI 호환 · 사용자 지정", "http://127.0.0.1:1234/v1", "",
        "", group="사용자 지정", protocols=["chat", "responses"], json_mode="schema", usage=True,
        note="기타 업체나 로컬 호환 서버의 주소와 모델 ID를 직접 입력하십시오."),
}

# Keep the old tuple API and initial profiles compatible. Newly added presets do
# not create profiles, enable credentials, or perform network I/O automatically.
CATALOG = {key: (value["name"], value["baseUrl"], value["env"]) for key, value in PRESETS.items()}
LEGACY_PROFILES = ("openai", "gemini", "anthropic", "openai-compatible")


def public_catalog():
    return [{"id": key, **value} for key, value in PRESETS.items()]
