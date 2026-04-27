#!/usr/bin/env python3
"""
LLM Proxy — Anthropic-Compatible Gateway
Supports OpenAI-compatible, Google Generative AI, and Ollama providers.

QUICK START:
  python proxy.py                         # HTTP  → ANTHROPIC_BASE_URL=http://localhost:8082
  python proxy.py --https                 # HTTPS → ANTHROPIC_BASE_URL=https://localhost:8082
  python proxy.py --ssl-cert cert.pem --ssl-key key.pem  # Custom certs
"""
import argparse, asyncio, json, os, ssl, uuid
from typing import Any, AsyncGenerator, Dict, List
import httpx, uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="LLM Proxy — Anthropic Gateway", version="1.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

providers: List[Dict] = []
model_registry: Dict[str, Dict] = {}

def load_config() -> Dict:
    cfg_path = os.environ.get("PROXY_CONFIG", "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            return json.load(f)
    return {"providers": []}

def resolve(value: str) -> str:
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        return os.environ.get(value[2:-1], "")
    return value or ""

async def _openai_models(provider, client):
    base = provider["base_url"].rstrip("/")
    key  = resolve(provider.get("api_key", ""))
    headers = {"Content-Type": "application/json"}
    if key: headers["Authorization"] = f"Bearer {key}"
    for k, v in provider.get("extra_headers", {}).items():
        headers[k] = resolve(v)
    try:
        r = await client.get(f"{base}/models", headers=headers, timeout=15.0)
        if r.status_code == 200:
            data = r.json()
            items = data.get("data") or data.get("models") or []
            return [{"id": m["id"], "name": m.get("name", m["id"])} for m in items]
    except Exception as e:
        print(f"  [WARN] {provider['name']} model fetch failed: {e}")
    return []

async def _google_models(provider, client):
    """Fetch Google Gemini models. Returns only models supporting generateContent."""
    key = resolve(provider.get("api_key", ""))
    if not key:
        print(f"  [WARN] Google provider '{provider['name']}' has no API key — skipping.")
        return []
    # Support override model list in config (avoids API quota on startup)
    if provider.get("models"):
        return [{"id": m, "name": m} for m in provider["models"]]
    try:
        r = await client.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": key}, timeout=15.0)
        if r.status_code == 200:
            out = []
            for m in r.json().get("models", []):
                if "generateContent" in m.get("supportedGenerationMethods", []):
                    mid = m["name"].replace("models/", "")
                    out.append({"id": mid, "name": m.get("displayName", mid)})
            return out
        else:
            print(f"  [WARN] Google model list returned HTTP {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"  [WARN] Google model fetch failed: {e}")
    return []

async def _ollama_models(provider, client):
    base = provider["base_url"].rstrip("/")
    for path in ["/v1/models", "/api/tags"]:
        try:
            r = await client.get(f"{base}{path}", timeout=10.0)
            if r.status_code == 200:
                data = r.json()
                items = data.get("data") or data.get("models") or []
                if items:
                    key = "id" if "id" in items[0] else "name"
                    return [{"id": m[key], "name": m[key]} for m in items]
        except Exception:
            continue
    return []

async def refresh_models():
    global model_registry
    registry = {}
    print("\n🔄 Refreshing models from all providers...")
    async with httpx.AsyncClient() as client:
        for prov in providers:
            ptype = prov.get("type", "openai").lower()
            pname = prov["name"]
            print(f"  -> {pname} ({ptype})")
            if ptype == "openai":   models = await _openai_models(prov, client)
            elif ptype == "google": models = await _google_models(prov, client)
            elif ptype == "ollama": models = await _ollama_models(prov, client)
            else: models = []
            for m in models:
                mid = f"{pname}/{m['id']}"
                registry[mid] = {"provider": prov, "original_id": m["id"],
                                  "display_name": m.get("name", m["id"]), "proxy_id": mid}
            print(f"     + {len(models)} model(s)")
    model_registry = registry
    print(f"\n✅ Total models available: {len(model_registry)}\n")

@app.on_event("startup")
async def startup():
    global providers
    cfg = load_config()
    providers = cfg.get("providers", [])
    print(f"Loaded {len(providers)} provider(s)")
    await refresh_models()

@app.get("/health")
async def health():
    return {"status": "ok", "models": len(model_registry),
            "providers": [p["name"] for p in providers]}

@app.post("/v1/models/refresh")
async def models_refresh():
    await refresh_models()
    return {"refreshed": True, "model_count": len(model_registry)}

@app.get("/v1/models")
async def list_models():
    """List all models in Anthropic format (compatible with Claude Code /claude desktop)."""
    data = [{"type": "model", "id": mid, "display_name": info["display_name"],
             "created_at": "2024-01-01T00:00:00Z"}
            for mid, info in model_registry.items()]
    return {"data": sorted(data, key=lambda x: x["id"])}

@app.post("/v1/messages")
async def messages(request: Request):
    body = await request.json()
    model_id = body.get("model", "")
    if model_id not in model_registry:
        raise HTTPException(400, f"Model '{model_id}' not found. GET /v1/models for options.")
    info = model_registry[model_id]
    prov, orig_id, ptype = info["provider"], info["original_id"], info["provider"].get("type","openai").lower()
    if ptype in ("openai", "ollama"): return await _route_openai(body, prov, orig_id)
    elif ptype == "google":           return await _route_google(body, prov, orig_id)
    else: raise HTTPException(400, f"Unsupported provider type: {ptype}")

def _to_oai_messages(body):
    msgs = []
    system = body.get("system")
    if system:
        txt = " ".join(b.get("text","") for b in system if b.get("type")=="text") if isinstance(system, list) else str(system)
        msgs.append({"role": "system", "content": txt})
    for msg in body.get("messages", []):
        role, content = msg["role"], msg["content"]
        if isinstance(content, str):
            msgs.append({"role": role, "content": content}); continue
        text_parts, tool_calls = [], []
        for blk in content:
            bt = blk.get("type")
            if bt == "text": text_parts.append(blk["text"])
            elif bt == "tool_use":
                tool_calls.append({"id": blk["id"], "type": "function",
                    "function": {"name": blk["name"], "arguments": json.dumps(blk.get("input",{}))}})
            elif bt == "tool_result":
                tc = blk.get("content","")
                if isinstance(tc, list): tc = " ".join(b.get("text","") for b in tc if b.get("type")=="text")
                msgs.append({"role":"tool","tool_call_id":blk.get("tool_use_id",""),"content":str(tc)}); continue
        m: Dict[str,Any] = {"role": role, "content": "\n".join(text_parts) or None}
        if tool_calls: m["tool_calls"] = tool_calls
        msgs.append(m)
    return msgs

def _oai_to_anthropic(oai, model_id):
    choice = (oai.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    usage = oai.get("usage", {})
    blocks = []
    if msg.get("content"): blocks.append({"type":"text","text":msg["content"]})
    for tc in (msg.get("tool_calls") or []):
        fn = tc.get("function",{})
        try: inp = json.loads(fn.get("arguments","{}"))
        except: inp = {}
        blocks.append({"type":"tool_use","id":tc.get("id",f"toolu_{uuid.uuid4().hex[:24]}"),
                        "name":fn.get("name",""),"input":inp})
    fr = choice.get("finish_reason","stop")
    return {"id":f"msg_{oai.get('id',uuid.uuid4().hex)[:24]}","type":"message",
            "role":"assistant","content":blocks,"model":model_id,
            "stop_reason":"tool_use" if fr=="tool_calls" else "end_turn",
            "stop_sequence":None,
            "usage":{"input_tokens":usage.get("prompt_tokens",0),"output_tokens":usage.get("completion_tokens",0)}}

def _tools_to_oai(tools):
    return [{"type":"function","function":{"name":t.get("name",""),
             "description":t.get("description",""),"parameters":t.get("input_schema",{})}} for t in tools]

async def _route_openai(body, provider, orig_id):
    base = provider["base_url"].rstrip("/")
    key  = resolve(provider.get("api_key",""))
    headers = {"Content-Type":"application/json"}
    if key: headers["Authorization"] = f"Bearer {key}"
    for k,v in provider.get("extra_headers",{}).items(): headers[k]=resolve(v)
    oai_body: Dict[str,Any] = {"model":orig_id,"messages":_to_oai_messages(body),
        "max_tokens":body.get("max_tokens",4096),"stream":body.get("stream",False),
        "temperature":body.get("temperature",1.0)}
    if body.get("stop_sequences"): oai_body["stop"] = body["stop_sequences"]
    if body.get("tools"): oai_body["tools"] = _tools_to_oai(body["tools"]); oai_body["tool_choice"]="auto"
    if body.get("stream",False):
        return StreamingResponse(_stream_oai(base,headers,oai_body,body.get("model")),
            media_type="text/event-stream",
            headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
    async with httpx.AsyncClient() as client:
        try:
            r = await client.post(f"{base}/chat/completions",headers=headers,json=oai_body,timeout=180.0)
            r.raise_for_status()
            return JSONResponse(_oai_to_anthropic(r.json(), body.get("model")))
        except httpx.HTTPStatusError as e:
            raise HTTPException(e.response.status_code, detail=e.response.text)

async def _stream_oai(base, headers, oai_body, model_id) -> AsyncGenerator[str,None]:
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    out_tokens = 0
    tc_acc: Dict[int,Any] = {}
    ci = 0

    def sse(event, data): return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    yield sse("message_start",{"type":"message_start","message":{"id":msg_id,"type":"message",
        "role":"assistant","content":[],"model":model_id,"stop_reason":None,"stop_sequence":None,
        "usage":{"input_tokens":0,"output_tokens":0}}})
    yield sse("content_block_start",{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})
    yield sse("ping",{"type":"ping"})

    async with httpx.AsyncClient() as client:
        async with client.stream("POST",f"{base}/chat/completions",
                                  headers=headers,json=oai_body,timeout=180.0) as resp:
            async for raw in resp.aiter_lines():
                if not raw.startswith("data: "): continue
                payload = raw[6:]
                if payload.strip() == "[DONE]": break
                try: chunk = json.loads(payload)
                except: continue
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta",{})
                finish = choice.get("finish_reason")
                text = delta.get("content") or ""
                if text:
                    out_tokens += 1
                    yield sse("content_block_delta",{"type":"content_block_delta","index":0,
                        "delta":{"type":"text_delta","text":text}})
                for tc in (delta.get("tool_calls") or []):
                    idx = tc.get("index",0)
                    if idx not in tc_acc:
                        tc_acc[idx] = {"id":tc.get("id",f"toolu_{uuid.uuid4().hex[:16]}"),"name":"","arguments":""}
                    tc_acc[idx]["arguments"] += tc.get("function",{}).get("arguments","")
                    if tc.get("function",{}).get("name"): tc_acc[idx]["name"] = tc["function"]["name"]
                if finish:
                    yield sse("content_block_stop",{"type":"content_block_stop","index":0}); ci=1
                    for tc_info in sorted(tc_acc.values(), key=lambda x: x.get("index",0)):
                        try: inp = json.loads(tc_info["arguments"] or "{}")
                        except: inp = {}
                        yield sse("content_block_start",{"type":"content_block_start","index":ci,
                            "content_block":{"type":"tool_use","id":tc_info["id"],"name":tc_info["name"],"input":{}}})
                        yield sse("content_block_delta",{"type":"content_block_delta","index":ci,
                            "delta":{"type":"input_json_delta","partial_json":json.dumps(inp)}})
                        yield sse("content_block_stop",{"type":"content_block_stop","index":ci}); ci+=1
                    stop = "tool_use" if finish=="tool_calls" else "end_turn"
                    yield sse("message_delta",{"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":None},
                        "usage":{"output_tokens":out_tokens}})
                    yield sse("message_stop",{"type":"message_stop"}); return

    yield sse("content_block_stop",{"type":"content_block_stop","index":0})
    yield sse("message_delta",{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":None},
        "usage":{"output_tokens":out_tokens}})
    yield sse("message_stop",{"type":"message_stop"})

async def _route_google(body, provider, orig_id):
    key = resolve(provider.get("api_key",""))
    if not key: raise HTTPException(400,"Google API key not configured")
    contents, system_instruction = [], None
    sys_val = body.get("system")
    if sys_val:
        sys_txt = " ".join(b.get("text","") for b in sys_val if b.get("type")=="text") if isinstance(sys_val,list) else str(sys_val)
        system_instruction = {"parts":[{"text":sys_txt}]}
    for msg in body.get("messages",[]):
        role = "user" if msg["role"]=="user" else "model"
        content = msg["content"]
        parts = [{"text":content}] if isinstance(content,str) else [
            {"text":blk["text"]} for blk in content if blk.get("type")=="text"]
        contents.append({"role":role,"parts":parts})
    g_body: Dict[str,Any] = {"contents":contents,
        "generationConfig":{"maxOutputTokens":body.get("max_tokens",8192),"temperature":body.get("temperature",1.0)}}
    if system_instruction: g_body["systemInstruction"] = system_instruction
    if body.get("stop_sequences"): g_body["generationConfig"]["stopSequences"] = body["stop_sequences"]
    if body.get("tools"):
        g_body["tools"] = [{"functionDeclarations":[{"name":t["name"],"description":t.get("description",""),
            "parameters":t.get("input_schema",{})} for t in body["tools"]]}]

    is_stream = body.get("stream", False)
    if is_stream:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{orig_id}:streamGenerateContent"
        return StreamingResponse(
            _stream_google(url, key, g_body, body.get("model")),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{orig_id}:generateContent"
    async with httpx.AsyncClient() as client:
        try:
            r = await client.post(url, params={"key":key}, json=g_body, timeout=180.0)
            r.raise_for_status()
            gresp = r.json()
        except httpx.HTTPStatusError as e:
            raise HTTPException(e.response.status_code, detail=e.response.text)
    candidate = (gresp.get("candidates") or [{}])[0]
    parts = candidate.get("content",{}).get("parts",[])
    text = "".join(p.get("text","") for p in parts)
    usage_meta = gresp.get("usageMetadata",{})
    blocks = []
    if text: blocks.append({"type":"text","text":text})
    for p in parts:
        if "functionCall" in p:
            fc = p["functionCall"]
            blocks.append({"type":"tool_use","id":f"toolu_{uuid.uuid4().hex[:24]}",
                            "name":fc.get("name",""),"input":fc.get("args",{})})
    return JSONResponse({"id":f"msg_{uuid.uuid4().hex[:24]}","type":"message","role":"assistant",
        "content":blocks,"model":body.get("model"),
        "stop_reason":"tool_use" if any("functionCall" in p for p in parts) else "end_turn",
        "stop_sequence":None,
        "usage":{"input_tokens":usage_meta.get("promptTokenCount",0),
                 "output_tokens":usage_meta.get("candidatesTokenCount",0)}})

async def _stream_google(url, key, g_body, model_id) -> AsyncGenerator[str,None]:
    """Stream Google Gemini responses in Anthropic SSE format."""
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    out_tokens = 0

    def sse(event, data): return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    yield sse("message_start", {"type": "message_start", "message": {"id": msg_id, "type": "message",
        "role": "assistant", "content": [], "model": model_id, "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0}}})
    yield sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    yield sse("ping", {"type": "ping"})

    async with httpx.AsyncClient() as client:
        async with client.stream("POST", url, params={"key": key, "alt": "sse"}, json=g_body, timeout=180.0) as resp:
            async for raw in resp.aiter_lines():
                if not raw.startswith("data: "): continue
                payload = raw[6:].strip()
                if not payload: continue
                try: chunk = json.loads(payload)
                except: continue
                candidate = (chunk.get("candidates") or [{}])[0]
                parts = candidate.get("content", {}).get("parts", [])
                for p in parts:
                    text = p.get("text", "")
                    if text:
                        out_tokens += 1
                        yield sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                            "delta": {"type": "text_delta", "text": text}})

    yield sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield sse("message_delta", {"type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": out_tokens}})
    yield sse("message_stop", {"type": "message_stop"})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Proxy — Anthropic-Compatible Gateway")
    parser.add_argument("--https", action="store_true", help="Enable HTTPS (requires --ssl-cert and --ssl-key, or auto-generates self-signed)")
    parser.add_argument("--ssl-cert", default=os.environ.get("SSL_CERT_FILE", "cert.pem"), help="Path to SSL certificate file")
    parser.add_argument("--ssl-key",  default=os.environ.get("SSL_KEY_FILE",  "key.pem"),  help="Path to SSL private key file")
    parser.add_argument("--port", type=int, default=None, help="Override port")
    args = parser.parse_args()

    cfg  = load_config()
    srv  = cfg.get("server", {})
    host = srv.get("host", "0.0.0.0")
    port = args.port or int(os.environ.get("PROXY_PORT", srv.get("port", 8082)))

    use_https = args.https or srv.get("https", False)
    ssl_cert  = args.ssl_cert or srv.get("ssl_cert", "cert.pem")
    ssl_key   = args.ssl_key  or srv.get("ssl_key",  "key.pem")

    if use_https:
        # Auto-generate a self-signed cert if files don't exist
        if not (os.path.exists(ssl_cert) and os.path.exists(ssl_key)):
            print("\n🔐 Generating self-signed certificate...")
            try:
                import subprocess, sys
                subprocess.run([
                    sys.executable, "generate_certs.py",
                    "--cert", ssl_cert, "--key", ssl_key
                ], check=True)
            except Exception as e:
                print(f"  [ERROR] Could not generate certs: {e}")
                print("  Run: python generate_certs.py  (requires: pip install cryptography)")
                raise SystemExit(1)

        scheme = "https"
        print(f"\n🚀 LLM Proxy starting on https://{host}:{port}")
        print(f"   ✅ Set ANTHROPIC_BASE_URL=https://localhost:{port}")
        print(f"   ✅ Set ANTHROPIC_API_KEY=proxy-key  (any value)")
        print(f"   ⚠️  If using self-signed cert, set: ANTHROPIC_UNSAFE_SKIP_VERIFY=true")
        print(f"   📋 Claude Desktop config → see README for claude_desktop_config.json example\n")
        uvicorn.run(app, host=host, port=port, log_level="info",
                    ssl_certfile=ssl_cert, ssl_keyfile=ssl_key)
    else:
        print(f"\n🚀 LLM Proxy starting on http://{host}:{port}")
        print(f"   ✅ Set ANTHROPIC_BASE_URL=http://localhost:{port}")
        print(f"   ✅ Set ANTHROPIC_API_KEY=proxy-key  (any value)\n")
        uvicorn.run(app, host=host, port=port, log_level="info")
