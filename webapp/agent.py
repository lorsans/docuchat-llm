from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5")
memory = MemorySaver()

NOTES_FILE = "webapp/notes.txt"


@tool
def salva_nota(testo: str) -> str:
    """Salva una nota o promemoria."""
    with open(NOTES_FILE, "a", encoding="utf-8") as f:
        f.write(testo + "\n")
    return f"Nota salvata: {testo}"


@tool
def leggi_note() -> str:
    """Legge tutte le note salvate."""
    try:
        with open(NOTES_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
            return content or "Nessuna nota salvata."
    except FileNotFoundError:
        return "Nessuna nota salvata."


@tool
def elimina_nota(testo: str) -> str:
    """Elimina una nota specifica. Passa il testo esatto della nota."""
    try:
        with open(NOTES_FILE, "r", encoding="utf-8") as f:
            note = f.readlines()
        nuove_note = [n for n in note if n.strip() != testo.strip()]
        if len(nuove_note) == len(note):
            return f"Nota non trovata: {testo}"
        with open(NOTES_FILE, "w", encoding="utf-8") as f:
            f.writelines(nuove_note)
        return f"Nota eliminata: {testo}"
    except FileNotFoundError:
        return "Nessuna nota salvata."


@tool
def esegui_python(codice: str) -> str:
    """Esegue un frammento di codice Python e restituisce l'output."""
    import subprocess
    try:
        result = subprocess.run(
            ["python", "-c", codice],
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.stdout or result.stderr or "Eseguito senza output."
    except subprocess.TimeoutExpired:
        return "ERRORE: Timeout superato."
    except Exception as e:
        return f"ERRORE: {e}"


agent = create_react_agent(
    llm,
    tools=[salva_nota, leggi_note, elimina_nota, esegui_python],
    checkpointer=memory,
    prompt="Sei un assistente per sviluppatori. Puoi salvare note, leggerle, "
        "eliminarle ed eseguire codice Python. Rispondi in modo conciso "
        "e in testo semplice senza markdown."
)


def agent_chat(message: str, session_id: str) -> str:
    config = {"configurable": {"thread_id": session_id}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config=config
    )
    return result["messages"][-1].content