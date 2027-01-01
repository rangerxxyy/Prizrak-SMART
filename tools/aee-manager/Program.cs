using System.Diagnostics;
using System.IO.Compression;
using System.Net;

internal static class Program
{
    [STAThread]
    static void Main()
    {
        ApplicationConfiguration.Initialize();
        Application.Run(new ManagerForm());
    }
}

sealed class ManagerForm : Form
{
    const string RepoZip = "https://codeload.github.com/rangerxxyy/Prizrak-SMART/zip/refs/heads/exp/aee";
    const string PythonInstaller = "https://www.python.org/ftp/python/3.13.12/python-3.13.12-amd64.exe";
    const string ClockSha = "55bd5b50941e0cc9714714bbcca1e86b7d8a971aca030fefd0046400bdba18a9";
    readonly string Root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Prizrak-SMART-AEE");
    readonly TextBox log = new() { Multiline=true, ReadOnly=true, ScrollBars=ScrollBars.Vertical, Dock=DockStyle.Fill, BackColor=Color.FromArgb(20,24,31), ForeColor=Color.Gainsboro, Font=new Font("Consolas",9) };
    readonly Label state = new() { Text="Не настроено", AutoSize=true, ForeColor=Color.DarkOrange };
    readonly NumericUpDown hours = new() { Minimum=1, Maximum=168, Value=24, Width=70 };
    readonly NumericUpDown threads = new() { Minimum=1, Maximum=Math.Max(1,Environment.ProcessorCount), Value=Math.Min(8,Math.Max(1,Environment.ProcessorCount)), Width=70 };
    readonly Button setup = new() { Text="1. Установить / обновить", AutoSize=true };
    readonly Button start = new() { Text="2. Запустить обучение", AutoSize=true, Enabled=false };
    readonly Button stop = new() { Text="Остановить процесс", AutoSize=true, Enabled=false };
    readonly Button statusBtn = new() { Text="Статус обучения", AutoSize=true, Enabled=false };
    readonly Button export = new() { Text="Экспортировать лучшую модель", AutoSize=true, Enabled=false };
    Process? worker;
    string? python;
    string ModelRoot => Path.Combine(Root,"tools","smart-model");
    string Work => Path.Combine(ModelRoot,"v13");
    string VenvPython => Path.Combine(Work,".venv","Scripts","python.exe");
    string StateDir => Path.Combine(Work,"aee-state");
    bool busy;

    public ManagerForm()
    {
        Text="Prizrak-SMART · AEE Manager";
        Width=1000; Height=700; MinimumSize=new Size(780,540);
        StartPosition=FormStartPosition.CenterScreen;
        BackColor=Color.FromArgb(31,37,48); ForeColor=Color.White;
        var header=new Label { Text="Prizrak-SMART  |  Autonomous Evolution", Font=new Font("Segoe UI",17,FontStyle.Bold), AutoSize=true, ForeColor=Color.White, Padding=new Padding(0,0,0,8) };
        var subtitle=new Label { Text="Локальное обучение AEE · экспериментальная ветка exp/aee · модель Clock остаётся неизменной", AutoSize=true, ForeColor=Color.LightGray };
        var top=new FlowLayoutPanel { Dock=DockStyle.Top, Height=105, FlowDirection=FlowDirection.TopDown, Padding=new Padding(16), BackColor=Color.FromArgb(39,47,61) };
        top.Controls.Add(header); top.Controls.Add(subtitle);
        var actions=new FlowLayoutPanel { Dock=DockStyle.Top, Height=105, Padding=new Padding(12), WrapContents=true };
        foreach(var b in new[]{setup,start,stop,statusBtn,export}) { b.Margin=new Padding(5); b.Height=34; b.FlatStyle=FlatStyle.Flat; b.BackColor=Color.FromArgb(57,72,93); b.ForeColor=Color.White; actions.Controls.Add(b); }
        var config=new FlowLayoutPanel { Dock=DockStyle.Top, Height=48, Padding=new Padding(16,6,6,6) };
        config.Controls.Add(new Label{Text="Длительность, ч:",AutoSize=true,Padding=new Padding(0,7,0,0)}); config.Controls.Add(hours);
        config.Controls.Add(new Label{Text="Потоки CPU:",AutoSize=true,Padding=new Padding(12,7,0,0)}); config.Controls.Add(threads);
        config.Controls.Add(new Label{Text="Состояние:",AutoSize=true,Padding=new Padding(16,7,0,0)}); config.Controls.Add(state);
        Controls.Add(log); Controls.Add(config); Controls.Add(actions); Controls.Add(top);
        setup.Click += async (_,_) => await SetupAsync();
        start.Click += async (_,_) => await StartAsync();
        stop.Click += (_,_) => StopWorker();
        statusBtn.Click += async (_,_) => await RunStatusAsync();
        export.Click += async (_,_) => await ExportAsync();
        Log("Готово. Нажми «Установить / обновить». Данные и модели будут храниться в:");
        Log(Root);
    }

    void Log(string s) { if(IsDisposed)return; if(InvokeRequired){BeginInvoke(()=>Log(s));return;} log.AppendText($"[{DateTime.Now:HH:mm:ss}] {s}{Environment.NewLine}"); }
    void SetState(string s, Color c) { state.Text=s; state.ForeColor=c; }
    void SetBusy(bool v) { busy=v; setup.Enabled=!v; start.Enabled=!v && File.Exists(VenvPython); stop.Enabled=v && worker!=null; statusBtn.Enabled=!v && File.Exists(VenvPython); export.Enabled=!v && File.Exists(VenvPython); }

    async Task SetupAsync()
    {
        if(busy)return; SetBusy(true); SetState("Настройка…",Color.Gold);
        try {
            Directory.CreateDirectory(Root);
            python=FindPython();
            if(python==null) {
                Log("Python 3.13 не найден. Загружаю официальный установщик python.org…");
                var installer=Path.Combine(Root,"python-3.13.12-amd64.exe");
                using(var http=new HttpClient()) { http.Timeout=TimeSpan.FromMinutes(10); var bytes=await http.GetByteArrayAsync(PythonInstaller); await File.WriteAllBytesAsync(installer,bytes); }
                if(!VerifyAuthenticode(installer)) throw new Exception("Authenticode-подпись установщика недействительна или издатель не Python Software Foundation. Установка отменена.");
                Log("Подпись установщика проверена. Устанавливаю Python для текущего пользователя…");
                var install=await RunAsync(installer,"/quiet InstallAllUsers=0 PrependPath=0 Include_launcher=1 Include_test=0",Root);
                if(install!=0) throw new Exception("Установщик Python завершился с кодом "+install);
                python=FindPython();
                if(python==null) throw new Exception("Python установлен, но python.exe не найден. Перезапусти приложение.");
            }
            Log("Python: "+python);
            var zip=Path.Combine(Root,"source.zip"); var extract=Path.Combine(Root,"extract");
            Log("Загружаю актуальные исходники exp/aee с GitHub…");
            using(var http=new HttpClient()) { http.Timeout=TimeSpan.FromMinutes(10); var bytes=await http.GetByteArrayAsync(RepoZip); await File.WriteAllBytesAsync(zip,bytes); }
            if(Directory.Exists(extract))Directory.Delete(extract,true); Directory.CreateDirectory(extract);
            ZipFile.ExtractToDirectory(zip,extract);
            var folder=Directory.GetDirectories(extract).Single();
            var sourceModelRoot=Path.Combine(folder,"tools","smart-model");
            if(!File.Exists(Path.Combine(sourceModelRoot,"evolution.py")) ||
               !File.Exists(Path.Combine(sourceModelRoot,"v13","auto_evolve.py")) ||
               !File.Exists(Path.Combine(sourceModelRoot,"v13","finalists","clock.bin")))
                throw new Exception("В исходниках отсутствует evolution.py, auto_evolve.py или finalists/clock.bin.");
            Directory.CreateDirectory(ModelRoot);
            // Refresh code and required sibling modules, but preserve local venv and all training state.
            CopySourcePreservingState(sourceModelRoot,ModelRoot);
            if(!File.Exists(Path.Combine(ModelRoot,"evolution.py")))
                throw new Exception("Не удалось установить обязательный tools/smart-model/evolution.py.");
            Log("Исходники v13 и соседний evolution.py установлены; .venv и aee-state сохранены.");
            Log("Создаю виртуальное окружение…");
            if(await RunAsync(python,"-m venv .venv",Work)!=0)throw new Exception("Не удалось создать .venv");
            Log("Устанавливаю NumPy, SciPy, LightGBM, OSQP и Optuna…");
            if(await RunAsync(VenvPython,"-m pip install --upgrade pip",Work)!=0)throw new Exception("Не удалось обновить pip");
            if(await RunAsync(VenvPython,"-m pip install -r requirements.txt optuna",Work)!=0)throw new Exception("Не удалось установить зависимости");
            Log("Проверяю SHA-256 замороженной Clock…");
            var check="from cohorts import CLOCK, CLOCK_SHA256, sha; actual=sha(CLOCK.path); print(actual); assert actual==CLOCK_SHA256; assert actual=='"+ClockSha+"'";
            if(await RunAsync(VenvPython,"-c \""+check+"\"",Work)!=0)throw new Exception("SHA-256 Clock не совпал. Обучение заблокировано.");
            if(await RunAsync(VenvPython,"-m py_compile auto_evolve.py",Work)!=0)throw new Exception("Компиляция auto_evolve.py не прошла");
            Log("Установка и проверки завершены. Можно запускать обучение.");
            SetState("Готово",Color.LightGreen);
        } catch(Exception ex) { Log("ОШИБКА: "+ex.Message); SetState("Ошибка",Color.OrangeRed); }
        finally { SetBusy(false); }
    }

    async Task StartAsync()
    {
        if(busy || !File.Exists(VenvPython))return;
        var args=$"auto_evolve.py --hours {(int)hours.Value} --threads {(int)threads.Value} --state aee-state";
        if(File.Exists(Path.Combine(StateDir,"optuna-v2.sqlite")) || File.Exists(Path.Combine(StateDir,"history.sqlite"))) args+=" --resume";
        await RunWorkerAsync(args,"Обучение запущено");
    }
    async Task RunStatusAsync() { await RunWorkerAsync("auto_evolve.py --status --state aee-state","Проверка состояния"); }
    async Task ExportAsync() { await RunWorkerAsync("auto_evolve.py --export-best --state aee-state","Экспорт лучшего кандидата"); }

    async Task RunWorkerAsync(string args,string label)
    {
        if(busy)return; SetBusy(true); SetState(label,Color.LightSkyBlue);
        try {
            worker=new Process { StartInfo=new ProcessStartInfo { FileName=VenvPython, Arguments=args, WorkingDirectory=Work, UseShellExecute=false, RedirectStandardOutput=true, RedirectStandardError=true, CreateNoWindow=true } };
            worker.OutputDataReceived+=(_,e)=>{if(e.Data!=null)Log(e.Data);};
            worker.ErrorDataReceived+=(_,e)=>{if(e.Data!=null)Log("ERR: "+e.Data);};
            worker.Start(); worker.BeginOutputReadLine(); worker.BeginErrorReadLine();
            stop.Enabled=true;
            await worker.WaitForExitAsync();
            Log("Процесс завершён, код: "+worker.ExitCode);
            SetState(worker.ExitCode==0?"Завершено":"Завершено с ошибкой",worker.ExitCode==0?Color.LightGreen:Color.OrangeRed);
        } catch(Exception ex){Log("ОШИБКА: "+ex.Message);SetState("Ошибка",Color.OrangeRed);}
        finally { worker?.Dispose(); worker=null; SetBusy(false); }
    }
    void StopWorker()
    {
        if(worker==null)return;
        try { worker.Kill(true); Log("Процесс остановлен принудительно. Завершённые trial сохранены; незавершённый RUNNING trial будет восстановлен при resume."); }
        catch(Exception ex){Log("Не удалось остановить: "+ex.Message);}
        SetState("Остановка",Color.Gold);
    }

    bool VerifyAuthenticode(string file)
    {
        try {
            var escaped=file.Replace("'","''");
            var script="$s=Get-AuthenticodeSignature -LiteralPath '"+escaped+"'; if($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notlike '*Python Software Foundation*'){exit 1}; exit 0";
            using var p=Process.Start(new ProcessStartInfo("powershell.exe","-NoProfile -NonInteractive -ExecutionPolicy Bypass -Command \""+script.Replace("\"","\\\"")+"\""){UseShellExecute=false,CreateNoWindow=true});
            p!.WaitForExit(); return p.ExitCode==0;
        } catch { return false; }
    }
    string? FindPython()
    {
        var candidates=new[]{
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs","Python","Python313","python.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),"Python313","python.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs","Python","Python313-32","python.exe")
        };
        foreach(var p in candidates)if(File.Exists(p))return p;
        foreach(var name in new[]{"python","py -3.13"}) {
            try { var psi=new ProcessStartInfo("where.exe",name=="python"?"python.exe":"py.exe"){UseShellExecute=false,RedirectStandardOutput=true,CreateNoWindow=true}; using var p=Process.Start(psi); var line=p?.StandardOutput.ReadLine(); p?.WaitForExit(3000); if(!string.IsNullOrWhiteSpace(line)&&File.Exists(line.Trim())) { if(name=="py -3.13")return line.Trim(); var v=ProcessVersion(line.Trim()); if(v.StartsWith("3.13"))return line.Trim(); } } catch {}
        }
        return null;
    }
    string ProcessVersion(string exe) { try { var p=Process.Start(new ProcessStartInfo(exe,"--version"){UseShellExecute=false,RedirectStandardOutput=true,RedirectStandardError=true,CreateNoWindow=true}); var s=p!.StandardOutput.ReadToEnd()+p.StandardError.ReadToEnd();p.WaitForExit();return s.Replace("Python ","").Trim();}catch{return "";} }
    async Task<int> RunAsync(string file,string args,string cwd)
    {
        Log("> "+Path.GetFileName(file)+" "+args);
        using var p=new Process { StartInfo=new ProcessStartInfo { FileName=file,Arguments=args,WorkingDirectory=cwd,UseShellExecute=false,RedirectStandardOutput=true,RedirectStandardError=true,CreateNoWindow=true } };
        p.OutputDataReceived+=(_,e)=>{if(e.Data!=null)Log(e.Data);}; p.ErrorDataReceived+=(_,e)=>{if(e.Data!=null)Log("ERR: "+e.Data);};
        p.Start();p.BeginOutputReadLine();p.BeginErrorReadLine();await p.WaitForExitAsync();return p.ExitCode;
    }
    static void CopySourcePreservingState(string src,string dst)
    {
        Directory.CreateDirectory(dst);
        foreach(var file in Directory.GetFiles(src))
            File.Copy(file,Path.Combine(dst,Path.GetFileName(file)),true);
        foreach(var dir in Directory.GetDirectories(src))
        {
            var name=Path.GetFileName(dir);
            if(name.Equals(".venv",StringComparison.OrdinalIgnoreCase) ||
               name.Equals("aee-state",StringComparison.OrdinalIgnoreCase) ||
               name.Equals("__pycache__",StringComparison.OrdinalIgnoreCase) ||
               name.Equals(".git",StringComparison.OrdinalIgnoreCase))
                continue;
            CopySourcePreservingState(dir,Path.Combine(dst,name));
        }
    }
}