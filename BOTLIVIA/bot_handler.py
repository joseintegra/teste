import os
import json
import time
import requests
from botbuilder.core import ActivityHandler, TurnContext
import google.generativeai as genai
from dotenv import load_dotenv

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()

# --- Configurações da Livia e Gemini ---
CLIENT_ID = os.getenv("LIVIA_CLIENT_ID")
WORKSPACE_ID = os.getenv("LIVIA_WORKSPACE_ID")
AUTH_KEY = os.getenv("LIVIA_AUTH_KEY")
API_KEY = os.getenv("LIVIA_API_KEY")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_LLM_MODEL = "gemini-1.5-flash-latest"


class AgenteLivia(ActivityHandler):
    def __init__(self, clientid, workspaceid, authkey, api_key):
        self.clientid = clientid
        self.workspaceid = workspaceid
        self.authkey = authkey
        self.api_key = api_key
        # Dicionário para armazenar a sessão de chat por ID de conversa
        self.chat_sessions = {}

        if not GEMINI_API_KEY:
            raise ValueError("A variável de ambiente 'GEMINI_API_KEY' não está configurada.")

        genai.configure(api_key=GEMINI_API_KEY)
        self.gemini_model = genai.GenerativeModel(GEMINI_LLM_MODEL)
        print("Gemini API configurada para o fluxo de geração neste bot_handler.")

    async def on_message_activity(self, turn_context: TurnContext):
        # Força o service_url para a URL pública do LocalTunnel
        turn_context.activity.service_url = "https://biobot.loca.lt"

        conversation_id = turn_context.activity.conversation.id
        user_message = turn_context.activity.text

        # Base do prompt que define a personalidade do bot
        base_prompt = """
        Você é um assistente prestativo e simpático chamado Livia, e responde em português.
        Sua tarefa é responder à pergunta do usuário da melhor forma possível, mantendo a conversa fluida.
        """

        # Se não houver uma sessão de chat para esta conversa, crie uma e inicie-a com o prompt de personalidade
        if conversation_id not in self.chat_sessions:
            print(f"[Bot Handler] Iniciando nova sessão de chat para a conversa: {conversation_id}")
            self.chat_sessions[conversation_id] = self.gemini_model.start_chat(history=[
                {"role": "user", "parts": [base_prompt]},
                {"role": "model", "parts": ["Ok, compreendi. Eu sou a Livia, uma assistente prestativa."]}
            ])

        try:
            # Enviando a mensagem do usuário para a sessão de chat.
            chat_session = self.chat_sessions[conversation_id]
            response = await chat_session.send_message_async(user_message)
            msg = response.text

            # Envia a resposta pro usuário
            await turn_context.send_activity(f"{msg}")

        except Exception as e:
            # Se a chamada à API falhar, envie uma mensagem de erro
            await turn_context.send_activity(
                f"Ocorreu um erro ao processar sua solicitação: {str(e)}. Por favor, tente novamente.")
            print(f"Erro ao chamar a API do Gemini: {e}")
