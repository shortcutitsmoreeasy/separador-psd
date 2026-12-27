"""Arranca el servidor dentro del telefono y copia lo guardado a Descargas."""
import os, threading


def iniciar(carpeta, token, puerto):
    os.environ["SEPARADOR_AQUI"] = os.path.join(carpeta, "web")
    os.environ["SEPARADOR_SALIDA"] = salida = os.path.join(carpeta, "Salida")
    os.makedirs(salida, exist_ok=True)
    from flask import request
    from java import jclass
    from werkzeug.serving import make_server
    import app as programa

    publicados = set(os.listdir(salida))

    def solo_esta_app():      # otras apps del telefono no conocen la clave
        if request.cookies.get("clave") != token:
            return "no", 403

    programa.app.before_request_funcs.setdefault(None, []).insert(0, solo_esta_app)

    @programa.app.after_request
    def publica(respuesta):
        if request.method == "POST" and respuesta.status_code == 200 and request.path.endswith("guardar"):
            for n in sorted(set(os.listdir(salida)) - publicados):
                jclass("app.separador.psd.MainActivity").publicar(os.path.join(salida, n), n)
                publicados.add(n)
        return respuesta

    servidor = make_server("127.0.0.1", puerto, programa.app, threaded=True)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
