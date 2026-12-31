"""Responses 호환 제공자와 대체 모델을 시작 시 한 번 연결한다."""

from dataclasses import dataclass
import os
import re
import httpx
from urllib.parse import urlparse

from dotenv import dotenv_values
from openai import OpenAI

from .messages import TurnError


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    effort: str | None
    client: OpenAI | httpx.Client | None


def validate_route(name, model, effort):
    if not isinstance(model, str) or not re.fullmatch(r"[\w.:-]+", model):
        raise ValueError("선택한 제공자의 --model 이름을 확인하세요")
    if name == "anthropic":
        if not model.startswith("claude-"):
            raise ValueError("Anthropic의 --model 이름을 확인하세요")
        levels = ()
        if model in ("claude-opus-5-6", "claude-fable-5-2"):
            levels = ("low", "medium", "high", "xhigh", "max")
        elif model.startswith(("claude-sonnet-4-6", "claude-opus-4-6")):
            levels = ("low", "medium", "high")
        if effort is not None and effort not in levels:
            raise ValueError(f"Claude {model}의 reasoning_effort는 {', '.join(levels) or '미지원'}입니다")
    if name == "gemini":
        if not re.fullmatch(r"gemini-[a-zA-Z0-9.-]+", model):
            raise ValueError("Gemini의 --model 이름을 확인하세요")
        levels = ("low", "medium", "high") if model.startswith("gemini-3") else ()
        if model == "gemini-4-neon":
            levels = ("low", "medium", "high", "xhigh")
        if effort is not None and effort not in levels:
            raise ValueError(f"Gemini {model}의 reasoning_effort는 {', '.join(levels) or '미지원'}입니다")
    if name == "openai" and model.startswith(("gemini-", "claude-")):
        raise ValueError("--provider와 --model이 일치하지 않습니다")


def select_route(config, defaults, args, mode):
    routing = config.get("routing", {})
    providers = config.get("providers", {})
    if not isinstance(routing, dict) or not isinstance(providers, dict):
        raise ValueError("routing, providers 설정을 확인하세요")
    name = args.provider if args.provider is not None else routing.get("primary", "openai")
    if not isinstance(name, str) or not name:
        raise ValueError("--provider 이름을 확인하세요")
    if name == "claude":
        name = "anthropic"
    entry = providers.get(name, {})
    if not isinstance(entry, dict):
        raise ValueError("providers 설정을 확인하세요")
    options = (mode if name == "openai" else defaults.get("providers", {}).get(name, {})) | entry
    if name == "anthropic":
        config["providers"] = providers | {name: options}
    target = args.model if args.model is not None else options.get("model")
    effort = options.get("reasoning_effort")
    if args.model and args.model != options.get("model") and name == "openai" and not target.startswith(("gpt-5", "gpt-6", "o")):
        effort = None
    if args.reasoning_effort is not None:
        effort = args.reasoning_effort
    validate_route(name, target, effort)
    config["routing"] = routing | {"primary": name}
    return name, target, effort


def init_routes(stack, config, env_file, model, effort, local):
    routing = config.get("routing", {})
    providers = config.get("providers", {})
    if not isinstance(routing, dict) or not isinstance(providers, dict):
        raise ValueError("routing, providers 설정을 확인하세요")
    backups = routing.get("fallbacks", [])
    if not isinstance(backups, list):
        raise ValueError("routing.fallbacks 설정은 배열이어야 합니다")
    primary = dict(provider=routing.get("primary", "openai"), model=model, reasoning_effort=effort)
    secrets = {} if local else dotenv_values(env_file, interpolate=False)
    clients = {}
    routes = []
    for item in [primary, *backups]:
        if not isinstance(item, dict):
            raise ValueError("대체 모델 설정을 확인하세요")
        name, target = item.get("provider"), item.get("model")
        if not all(isinstance(v, str) and v.strip() for v in (name, target)):
            raise ValueError("provider와 model이 필요합니다")
        if name == "claude":
            name = "anthropic"
        validate_route(name, target, item.get("reasoning_effort"))
        if name == "anthropic" and name not in clients:
            from .transports.anthropic import connect
            clients[name] = None if local else stack.enter_context(connect(secrets, providers.get(name, {})))
        if name == "gemini" and name not in clients:
            from .transports.gemini import connect
            clients[name] = None if local else stack.enter_context(connect(secrets, providers.get(name, {})))
        if name not in clients:
            url, key_name = "https://api.openai.com/v1", "OPENAI_API_KEY"
            if name != "openai":
                entry = providers.get(name)
                if not isinstance(entry, dict):
                    raise ValueError("등록되지 않은 제공자입니다")
                url, key_name = entry.get("base_url"), entry.get("api_key_env")
                addr = urlparse(url) if isinstance(url, str) else None
                if (not addr or addr.scheme != "https" or not addr.hostname or addr.username
                        or addr.password or addr.query or addr.fragment or not isinstance(key_name, str)
                        or not key_name.isidentifier() or key_name in {"OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"}):
                    raise ValueError("호환 제공자는 HTTPS 주소와 전용 api_key_env가 필요합니다")
            client = None
            if not local:
                key = (secrets.get(key_name) or os.getenv(key_name) or "").strip()
                if not key:
                    raise TurnError(f"저장소 .env 또는 환경에 {key_name}가 필요합니다")
                client = stack.enter_context(OpenAI(api_key=key, base_url=url, max_retries=0,
                                                     http_client=httpx.Client(follow_redirects=False)))
            clients[name] = client
        client = clients[name]
        if client is not None and not hasattr(client, "_hermes_credentials"):
            from .credential_auth_recovery import Credentials
            if name == "gemini":
                key_name = client.hermes_key_name
            if name == "anthropic":
                key_name = "ANTHROPIC_API_KEY"
            header = {"gemini": "x-goog-api-key", "anthropic": "x-api-key"}.get(name)
            client._hermes_credentials = Credentials(env_file, key_name, header)
        route = Route(name, target, item.get("reasoning_effort"), client)
        if route in routes:
            raise ValueError("중복된 모델 경로입니다")
        routes.append(route)
    return tuple(routes)
