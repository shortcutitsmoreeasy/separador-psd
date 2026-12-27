package app.separador.psd;

import android.app.Activity;
import android.app.DownloadManager;
import android.content.*;
import android.net.Uri;
import android.os.*;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.View;
import android.webkit.*;
import android.widget.*;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;
import java.io.*;
import java.util.UUID;

public class MainActivity extends Activity {
    private static final String BASE = "http://127.0.0.1:5177";
    private static final int ELEGIR = 1;
    private static MainActivity yo;
    private static String clave;
    private WebView principal, detalle;
    private ValueCallback<Uri[]> respuesta;

    @Override
    protected void onCreate(Bundle estado) {
        super.onCreate(estado);
        yo = this;
        FrameLayout caja = new FrameLayout(this);
        TextView espera = new TextView(this);
        espera.setText("Abriendo Separador PSD...");
        espera.setPadding(40, 40, 40, 40);
        caja.addView(espera);
        setContentView(caja);
        new Thread(() -> {
            try {
                arrancar();
                runOnUiThread(() -> {
                    CookieManager.getInstance().setCookie(BASE, "clave=" + clave);
                    principal = vista("/");
                    detalle = vista("/detalle");
                    detalle.setVisibility(View.INVISIBLE);
                    caja.addView(principal);
                    caja.addView(detalle);
                });
            } catch (Throwable e) {
                runOnUiThread(() -> espera.setText("No se pudo abrir:\n\n" + e));
            }
        }).start();
    }

    // el servidor de Python se arranca una sola vez por proceso
    private synchronized void arrancar() throws IOException {
        if (clave != null) return;
        File web = new File(getFilesDir(), "web");
        web.mkdirs();
        for (String n : new String[]{"interfaz.html", "detalle.html"}) {
            try (InputStream in = getAssets().open("web/" + n);
                 OutputStream out = new FileOutputStream(new File(web, n))) {
                copiar(in, out);
            }
        }
        if (!Python.isStarted()) Python.start(new AndroidPlatform(getApplicationContext()));
        String nueva = UUID.randomUUID().toString();
        Python.getInstance().getModule("arranque").callAttr("iniciar", getFilesDir().getPath(), nueva, 5177);
        clave = nueva;
    }

    private static void copiar(InputStream in, OutputStream out) throws IOException {
        byte[] b = new byte[65536];
        for (int n; (n = in.read(b)) > 0; ) out.write(b, 0, n);
    }

    private WebView vista(String ruta) {
        WebView w = new WebView(this);
        WebSettings s = w.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setUseWideViewPort(true);
        s.setLoadWithOverviewMode(true);
        w.addJavascriptInterface(new Puente(), "Android");
        w.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageFinished(WebView v, String url) {
                try (InputStream in = getAssets().open("web/android.js")) {
                    ByteArrayOutputStream o = new ByteArrayOutputStream();
                    copiar(in, o);
                    v.evaluateJavascript(o.toString("UTF-8"), null);
                } catch (IOException e) {
                    avisar("Error: " + e);
                }
            }
        });
        w.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> cb, FileChooserParams p) {
                if (respuesta != null) respuesta.onReceiveValue(null);
                respuesta = cb;
                // Android no reconoce el tipo de los PSD: se muestran todos los archivos
                Intent i = new Intent(Intent.ACTION_GET_CONTENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*");
                i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, p.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE);
                startActivityForResult(i, ELEGIR);
                return true;
            }
        });
        w.loadUrl(BASE + ruta);
        return w;
    }

    @Override
    protected void onActivityResult(int pedido, int resultado, Intent datos) {
        if (pedido != ELEGIR || respuesta == null) return;
        Uri[] u = null;
        if (resultado == RESULT_OK && datos != null) {
            ClipData c = datos.getClipData();
            if (c != null) {
                u = new Uri[c.getItemCount()];
                for (int i = 0; i < u.length; i++) u[i] = c.getItemAt(i).getUri();
            } else if (datos.getData() != null) u = new Uri[]{datos.getData()};
        }
        respuesta.onReceiveValue(u);
        respuesta = null;
    }

    @Override
    public void onBackPressed() {
        if (detalle != null && detalle.getVisibility() == View.VISIBLE) {
            detalle.setVisibility(View.INVISIBLE);
            principal.setVisibility(View.VISIBLE);
        } else moveTaskToBack(true);
    }

    private void avisar(String t) {
        runOnUiThread(() -> Toast.makeText(this, t, Toast.LENGTH_LONG).show());
    }

    // --- llamadas desde Python
    public static void mostrarDetalle() {
        yo.runOnUiThread(() -> {
            yo.principal.setVisibility(View.INVISIBLE);
            yo.detalle.setVisibility(View.VISIBLE);
            yo.detalle.evaluateJavascript("trae()", null);
        });
    }

    public static void abrirDescargas() {
        yo.runOnUiThread(() -> yo.startActivity(new Intent(DownloadManager.ACTION_VIEW_DOWNLOADS)));
    }

    public static void publicar(String ruta, String nombre) throws IOException {
        Uri u = yo.nuevo(MediaStore.Downloads.EXTERNAL_CONTENT_URI, nombre, "application/octet-stream",
                Environment.DIRECTORY_DOWNLOADS + "/SeparadorPSD");
        try (InputStream in = new FileInputStream(ruta); OutputStream out = yo.getContentResolver().openOutputStream(u)) {
            copiar(in, out);
        }
        yo.avisar("Guardado en Descargas/SeparadorPSD: " + nombre);
    }

    private Uri nuevo(Uri coleccion, String nombre, String tipo, String carpeta) throws IOException {
        ContentValues v = new ContentValues();
        v.put(MediaStore.MediaColumns.DISPLAY_NAME, nombre);
        v.put(MediaStore.MediaColumns.MIME_TYPE, tipo);
        v.put(MediaStore.MediaColumns.RELATIVE_PATH, carpeta);
        Uri u = getContentResolver().insert(coleccion, v);
        if (u == null) throw new IOException("No se pudo crear " + nombre);
        return u;
    }

    // --- llamadas desde las paginas
    private class Puente {
        @JavascriptInterface
        public void copiarTexto(String t) {
            ((ClipboardManager) getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(ClipData.newPlainText("prompt", t));
        }

        @JavascriptInterface
        public void compartirImagen(String datos) throws IOException {
            byte[] b = Base64.decode(datos.substring(datos.indexOf(',') + 1), Base64.DEFAULT);
            Uri u = nuevo(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "separador_" + System.currentTimeMillis() + ".png",
                    "image/png", Environment.DIRECTORY_PICTURES + "/SeparadorPSD");
            try (OutputStream out = getContentResolver().openOutputStream(u)) {
                out.write(b);
            }
            Intent i = new Intent(Intent.ACTION_SEND).setType("image/png").putExtra(Intent.EXTRA_STREAM, u)
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(i, "Enviar a Gemini"));
        }
    }
}
