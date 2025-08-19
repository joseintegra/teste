import os
import sys
import traceback
from aiohttp import web
from botbuilder.integration.aiohttp import CloudAdapter, ConfigurationBotFrameworkAuthentication
from bot_handler import AgenteLivia
import logging

bot_authentication = ConfigurationBotFrameworkAuthentication({
    "MicrosoftAppId": os.environ.get("MicrosoftAppId", ""),
    "MicrosoftAppPassword": os.environ.get("MicrosoftAppPassword", ""),
    "MicrosoftAppType": "SingleTenant",
    "MicrosoftTenantId": os.environ.get("MicrosoftTenantId", ""),
})

ADAPTER = CloudAdapter(bot_authentication)

BOT = AgenteLivia(
   clientid=os.environ.get("CLIENT_ID", ""),
    workspaceid=os.environ.get("WORKSPACE_ID", ""),
    authkey=os.environ.get("AUTH_KEY", ""),
    api_key=os.environ.get("API_KEY", "")
)
async def on_error(context, error):
    print(f"Erro não tratado: {error}", file=sys.stderr)
    traceback.print_exc()
    await context.send_activity("Ops! Algo deu errado.")

logging.basicConfig(level=logging.DEBUG)

ADAPTER.on_turn_error = on_error

async def messages(req: web.Request) -> web.Response:
    if req.content_type != "application/json":
        return web.Response(status=415, text="Unsupported Media Type")
    response = await ADAPTER.process(req, BOT)

    if response:
        return web.json_response(data=response.body, status=response.status)

    return web.Response(status=200)

app = web.Application()
app.router.add_post("/api/messages", messages)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3979))  # Usa env PORT, ou 8000 por padrão
    web.run_app(app, host="0.0.0.0", port=port)