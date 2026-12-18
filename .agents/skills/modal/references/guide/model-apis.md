<span id="shared-endpoints"></span>

# Model APIs

<span id="pricing"></span>

Use Model APIs to call an open-weight model and [pay per token](/docs/guide/model-api-pricing). Modal runs the
model and manages capacity. To deploy custom weights or configure your own
capacity, see the [Endpoints guide](/docs/guide/endpoints).

<span id="create-a-shared-endpoint"></span>

## Create a Model API

Create a Model API from the [Model APIs dashboard](/model-apis).
You'll need a [Proxy Token](/docs/guide/webhook-proxy-auth) with access to your Environment.
You can create one during setup.

From the CLI, use `--shared` and specify the model by ID. For example, to use Kimi K3, run

```bash
modal endpoint create --shared --model moonshotai/Kimi-K3
```

<span id="send-your-first-request"></span>

## Send a request

Model APIs support OpenAI-compatible APIs and the Anthropic-compatible Messages
API. To send a Chat Completions request, copy the service URL and model name
from the dashboard's request examples and use your Proxy Token credentials.

```bash
export MODAL_PROXY_TOKEN_ID="wk-..."
export MODAL_PROXY_TOKEN_SECRET="ws-..."

curl "<your-model-api-url>/v1/chat/completions" \
  -H "Authorization: Bearer $MODAL_PROXY_TOKEN_ID.$MODAL_PROXY_TOKEN_SECRET" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-name>",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

To use your Model API with a coding agent, see [agent integrations](/docs/guide/endpoint-integrations).

## Model limits

Each model has limits that all Model APIs for that model in your Workspace
share. You can find them under **Model API limits** in
[Settings → Resource limits](/settings/limits).

### Concurrency limits

Each model has a limit on how many requests your Workspace can have in progress
at once. Requests to any Model API for that model count toward the same limit.
When you reach it, new requests to that model return HTTP `429`. Retry them
with exponential backoff and jitter.

### Uncached input token rate limits

Some models also have a limit on uncached input tokens (tokens the model processes
during prefill). Cached input tokens and output tokens don't count toward this
limit. All Model APIs for the same model in your Workspace share the limit. You can find these limits in the **Uncached input tokens** column.

The rate in tokens per minute is how quickly your token budget refills. Burst
tokens are the maximum credit you can save for bursts of traffic, not a
maximum prompt size. A request can use more than the available credit;
subsequent requests may have to wait for the budget to refill.

If your token budget hasn't recovered, the API returns HTTP `429` with
`error.code` set to `uncached_input_token_limit`. Wait at least the number of
seconds in the `Retry-After` header before retrying.

## Request routing

The model determines the routing region shown in its service URL. Modal routes
requests automatically. To help reuse cached prompt prefixes across turns, you
can send the same `Modal-Routing-Affinity-Key` value on each request in a
conversation. See [affinity routing](/docs/guide/endpoints#affinity-routing).

## EU models

EU models, such as `deepseek-ai/DeepSeek-V4.1-Flash-1017-EU`, keep inference traffic
within the European Economic Area (EEA) and are marked **EU** in the dashboard's
model selector. Their Model APIs route through `eu-west` and run only on
containers in the EEA.
