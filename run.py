import os

import uvicorn

if __name__ == "__main__":
    hosted = "PORT" in os.environ
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "0.0.0.0" if hosted else "127.0.0.1"),
        port=int(os.environ.get("PORT", "8080")),
        reload=not hosted,
    )