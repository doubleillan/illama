using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading.Tasks;
using System.Windows.Forms;

internal static class Installer {
    static string Extended(string path) {
        if (path.StartsWith(@"\\?\")) return path;
        return path.StartsWith(@"\\") ? @"\\?\UNC\"+path.Substring(2) : @"\\?\"+path;
    }
    internal static string Extract(string destination) {
        string root = Path.GetFullPath(destination);
        if (Directory.Exists(root) && Directory.GetFileSystemEntries(root).Length != 0)
            throw new Exception("Extraction destination must be empty.");
        Directory.CreateDirectory(root);
        using (Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("illama.package.zip"))
        using (ZipArchive zip = new ZipArchive(stream, ZipArchiveMode.Read)) {
            foreach (ZipArchiveEntry item in zip.Entries) {
                string target = Path.GetFullPath(Path.Combine(root, item.FullName.Replace('/', Path.DirectorySeparatorChar)));
                if (!target.StartsWith(root.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                    throw new Exception("Unsafe archive entry.");
                if (item.FullName.EndsWith("/")) { Directory.CreateDirectory(Extended(target)); continue; }
                Directory.CreateDirectory(Extended(Path.GetDirectoryName(target)));
                item.ExtractToFile(Extended(target), false);
            }
        }
        return root;
    }
    internal static string Quote(string value) {
        if (value.IndexOf('"') >= 0) throw new Exception("A path contains an invalid quote character.");
        return "\"" + value.TrimEnd('\\') + "\"";
    }
    internal static string Install(string bundle, string target, string previous) {
        string args = "-B " + Quote(Path.Combine(bundle,"install.py")) + " --bundle " + Quote(bundle) + " --root " + Quote(target);
        if (!String.IsNullOrWhiteSpace(previous)) args += " --migrate " + Quote(previous);
        var start = new ProcessStartInfo(Path.Combine(bundle,"app","runtime","python","python.exe"), args);
        start.UseShellExecute=false;start.CreateNoWindow=true;start.RedirectStandardOutput=true;start.RedirectStandardError=true;
        start.StandardOutputEncoding=System.Text.Encoding.UTF8;start.StandardErrorEncoding=System.Text.Encoding.UTF8;
        start.EnvironmentVariables["PYTHONUTF8"]="1";
        start.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]="1";
        using (Process p=Process.Start(start)) {
            Task<string> stdout=p.StandardOutput.ReadToEndAsync();Task<string> stderr=p.StandardError.ReadToEndAsync();
            p.WaitForExit();Task.WaitAll(stdout,stderr);
            if (p.ExitCode!=0) throw new Exception(stderr.Result+"\n"+stdout.Result);
            return stdout.Result;
        }
    }
    [STAThread] static int Main(string[] args) {
        AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling", false);
        AppContext.SetSwitch("Switch.System.IO.BlockLongPaths", false);
        Application.EnableVisualStyles();
        try {
            if (args.Length==1 && args[0].StartsWith("/extract=",StringComparison.OrdinalIgnoreCase)) {
                Extract(args[0].Substring(9));return 0;
            }
            Application.Run(new SetupForm());return 0;
        } catch (Exception e) {
            if (args.Length>0 && args[0].StartsWith("/extract=",StringComparison.OrdinalIgnoreCase)) {
                File.WriteAllText(Assembly.GetExecutingAssembly().Location+".extract-error.txt",e.ToString());
            } else MessageBox.Show(e.Message,"illama 설치 오류",MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
internal sealed class SetupForm:Form {
    TextBox target=new TextBox(),previous=new TextBox();CheckBox migrate=new CheckBox();Button install=new Button();Label status=new Label();bool busy=false;
    public SetupForm() {
        Text="illama 2026.10.25.1 새 설치";Width=700;Height=380;FormBorderStyle=FormBorderStyle.FixedDialog;MaximizeBox=false;StartPosition=FormStartPosition.CenterScreen;
        var info=new Label {Left=20,Top=16,Width=640,Height=65,Text="Windows x64 · NVIDIA RTX 50 시리즈(컴퓨트 기능 12.0)\nPython과 필수 패키지를 포함합니다. NVIDIA 드라이버는 필요합니다.\n기존 설치를 덮어쓰거나 서버를 종료하지 않습니다. 모델은 이동하지 않습니다."};Controls.Add(info);
        Controls.Add(new Label {Left=20,Top=90,Width=200,Text="새 설치 폴더"});
        target.SetBounds(20,113,550,25);target.Text=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),"AI","illama-20261025");Controls.Add(target);
        Button choose=new Button {Left=580,Top=111,Width=80,Text="선택"};choose.Click+=(s,e)=>Browse(target);Controls.Add(choose);
        migrate.SetBounds(20,157,640,25);migrate.Text="기존 PC 연결·모델 설정 가져오기 (모델과 대화는 기존 경로 참조)";Controls.Add(migrate);
        previous.SetBounds(20,187,550,25);previous.Text=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),"AI","illama");Controls.Add(previous);
        Button oldChoose=new Button {Left=580,Top=185,Width=80,Text="선택"};oldChoose.Click+=(s,e)=>Browse(previous);Controls.Add(oldChoose);
        status.SetBounds(20,232,640,48);status.Text="기존 폴더와 별개의 빈 폴더를 선택하십시오. 설치 후 직접 실행합니다.";Controls.Add(status);
        install.SetBounds(480,287,180,35);install.Text="새로 설치";install.Click+=async(s,e)=>await DoInstall();Controls.Add(install);
        FormClosing+=(s,e)=>{if(busy)e.Cancel=true;};
    }
    void Browse(TextBox box) {using(var d=new FolderBrowserDialog()){d.SelectedPath=box.Text;if(d.ShowDialog(this)==DialogResult.OK)box.Text=d.SelectedPath;}}
    async Task DoInstall() {
        string destination=target.Text;string old=migrate.Checked?previous.Text:null;
        if (Directory.Exists(destination)&&Directory.GetFileSystemEntries(destination).Length!=0) {MessageBox.Show("대상 폴더에 파일이 있습니다. 기존 설치와 다른 빈 폴더를 선택하십시오.");return;}
        install.Enabled=false;target.Enabled=false;previous.Enabled=false;migrate.Enabled=false;busy=true;
        status.Text="패키지 압축 해제·해시 검사·파일 설치 중입니다. 잠시 기다리십시오.";
        string temp=Path.Combine(Path.GetTempPath(),"illama-setup-"+Guid.NewGuid().ToString("N"));
        try {
            await Task.Run(()=>Installer.Install(Installer.Extract(temp),destination,old));
            status.Text="설치 완료: "+destination+"\nillama 실행.cmd를 직접 실행하십시오. 모델 추론 검증은 별도입니다.";
            install.Text="설치 완료";
            MessageBox.Show("설치했습니다.\n"+Path.Combine(destination,"illama 실행.cmd")+"\n\n이전 버전이 켜져 있으면 직접 종료한 뒤 새 버전을 실행하십시오.","illama");
            // Only our uniquely named temporary extraction directory is removed.
            try {
                if(Path.GetFileName(temp).StartsWith("illama-setup-")&&Path.GetDirectoryName(temp)==Path.GetTempPath().TrimEnd('\\'))Directory.Delete(temp,true);
            } catch(IOException) {} catch(UnauthorizedAccessException) {}
        } catch(Exception e) {status.Text="설치를 중단했습니다. 기존 설치는 보존됐습니다.";MessageBox.Show(e.Message+"\n\n진단용 압축 해제 폴더: "+temp,"설치 오류");install.Enabled=true;}
        finally {busy=false;target.Enabled=true;previous.Enabled=true;migrate.Enabled=true;}
    }
}
