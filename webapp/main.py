from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
import shutil
import os
from pydantic import BaseModel


from rag import index_document, get_documents, delete_document, rag_chat
from agent import agent_chat
from vision import analyze_image

DOCUMENTS_PATH = "webapp/documents"

app = FastAPI(debug=True)

class RagRequest(BaseModel):
    message: str
    history: list[dict] = []

class AgentRequest(BaseModel):
    message: str
    session_id: str

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        filename = file.filename
        filepath = os.path.join(DOCUMENTS_PATH, filename)
        with open(filepath, "wb") as f:
            f.write(content)
        chunks = index_document(filepath, filename)
        return {"message": f"File {filename} caricato.", "chunks": chunks}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
async def get_documents_list():
    return get_documents()

@app.delete("/documents/{filename}")
async def remove_document(filename: str):
    try:
        delete_document(filename)
        return {"message": f"File {filename} eliminato."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/rag/chat")
async def rag_chat_endpoint(request: RagRequest):
    try:
        return rag_chat(request.message, request.history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/agent/chat")
async def agent_chat_endpoint(request: AgentRequest):
    try:
        return {"answer": agent_chat(request.message, request.session_id)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/agent/vision")
async def agent_vision_endpoint(file: UploadFile = File(...), prompt: str = ""):
    try:
        content = await file.read()
        return analyze_image(content, file.content_type, prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

app.mount("/", StaticFiles(directory="webapp/static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)