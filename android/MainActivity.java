package in.omegaoffsetprinters.mayekvoice;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.util.Base64;
import android.webkit.*;
import android.widget.Toast;
import java.io.*;

public final class MainActivity extends Activity {
    private static final String SITE = "https://voice.local/";
    private WebView view;
    private PermissionRequest mic;
    private ValueCallback<Uri[]> picker;
    private final Export files = new Export();

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        view = new WebView(this);
        setContentView(view);
        view.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),
                i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());
            return i.consumeSystemWindowInsets();
        });
        WebSettings s = view.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        view.setWebViewClient(new WebViewClient(){
            public boolean shouldOverrideUrlLoading(WebView v,WebResourceRequest r){return true;}
            public WebResourceResponse shouldInterceptRequest(WebView v,WebResourceRequest r){
                String url=r.getUrl().toString();
                if(url.startsWith(SITE)){
                    String file=url.substring(SITE.length());
                    if(file.matches("[a-zA-Z0-9_.-]+")&&!file.startsWith(".")){
                        String type=file.endsWith(".js")||file.endsWith(".mjs")?"text/javascript":
                            file.endsWith(".css")?"text/css":file.endsWith(".html")?"text/html":
                            file.endsWith(".wasm")?"application/wasm":file.endsWith(".json")?"application/json":
                            file.endsWith(".ttf")?"font/ttf":"application/octet-stream";
                        try{
                            java.util.Map<String,String> headers=new java.util.HashMap<>();
                            headers.put("Cross-Origin-Opener-Policy","same-origin");
                            headers.put("Cross-Origin-Embedder-Policy","require-corp");
                            return new WebResourceResponse(type,type.startsWith("text/")?"UTF-8":null,
                                200,"OK",headers,getAssets().open(file));
                        }catch(IOException ignored){}
                    }
                }
                return new WebResourceResponse("text/plain","UTF-8",404,"Not Found",null,new ByteArrayInputStream(new byte[0]));
            }
        });
        view.setWebChromeClient(new WebChromeClient(){
            public void onPermissionRequest(PermissionRequest r){
                if(!"https".equals(r.getOrigin().getScheme())||!"voice.local".equals(r.getOrigin().getAuthority())||r.getResources().length!=1||
                    !PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(r.getResources()[0])){r.deny();return;}
                if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)==PackageManager.PERMISSION_GRANTED)
                    r.grant(r.getResources());
                else {mic=r;requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},1);}
            }
            public void onPermissionRequestCanceled(PermissionRequest r){if(mic==r)mic=null;}
            public boolean onShowFileChooser(WebView w,ValueCallback<Uri[]> cb,FileChooserParams p){
                if(picker!=null)picker.onReceiveValue(null);
                picker=cb;
                Intent intent=new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType(java.util.Arrays.asList(p.getAcceptTypes()).contains("audio/*")?"audio/*":"text/plain");
                startActivityForResult(intent,2);return true;
            }
        });
        view.addJavascriptInterface(files,"MayekFiles");
        view.loadUrl(SITE+"index.html");
    }
    public void onRequestPermissionsResult(int c,String[] p,int[] result){
        if(c==1&&mic!=null){
            if(result.length>0&&result[0]==PackageManager.PERMISSION_GRANTED)mic.grant(mic.getResources());
            else mic.deny();
            mic=null;
        }
    }
    private void notice(String msg){runOnUiThread(()->Toast.makeText(this,msg,Toast.LENGTH_LONG).show());}
    public final class Export {
        private String ext;
        private File file;
        private OutputStream output;
        @JavascriptInterface public synchronized void abort(){
            if(output!=null)try{output.close();}catch(IOException ignored){}
            output=null;
            if(file!=null)file.delete();
            file=null;
        }
        @JavascriptInterface public synchronized void begin(String e)throws IOException{
            if(file!=null||!("wav".equals(e)||"mp3".equals(e)||"txt".equals(e)||"srt".equals(e)))throw new IOException("Export unavailable");
            ext=e;file=File.createTempFile("audio","."+ext,getCacheDir());
            try{output=new BufferedOutputStream(new FileOutputStream(file));}
            catch(IOException failure){abort();throw failure;}
        }
        @JavascriptInterface public synchronized void append(String data)throws IOException{
            if(output==null)throw new IOException("Export not started");
            output.write(Base64.decode(data,Base64.NO_WRAP));
        }
        @JavascriptInterface public synchronized void finish(String name)throws IOException{
            if(output==null)throw new IOException("Export not started");
            output.close();output=null;
            Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType(ext.equals("wav")?"audio/wav":ext.equals("mp3")?"audio/mpeg":ext.equals("srt")?"application/x-subrip":"text/plain").putExtra(Intent.EXTRA_TITLE,name+"."+ext);
            runOnUiThread(()->{
                try{startActivityForResult(intent,3);}
                catch(android.content.ActivityNotFoundException e){abort();notice("No document picker available");}
            });
        }
        synchronized void save(Uri uri){
            if(file==null)return;
            File completed=file;
            file=null;
            new Thread(()->copy(completed,uri)).start();
        }
        private void copy(File completed,Uri uri){
            try{
                if(uri!=null)try(InputStream in=new FileInputStream(completed);OutputStream out=getContentResolver().openOutputStream(uri)){
                    byte[] b=new byte[65536];int n;
                    while((n=in.read(b))!=-1)out.write(b,0,n);

                }
                if(uri!=null)notice("File saved");
            }catch(Exception ex){notice("Unable to save file");}
            finally{completed.delete();}
        }
    }
    protected void onActivityResult(int code,int result,Intent data){
        super.onActivityResult(code,result,data);
        Uri uri=result==RESULT_OK&&data!=null?data.getData():null;
        if(code==2&&picker!=null){picker.onReceiveValue(uri==null?null:new Uri[]{uri});picker=null;}
        if(code==3)files.save(uri);
    }
    protected void onDestroy(){view.destroy();new Thread(files::abort).start();super.onDestroy();}
}
