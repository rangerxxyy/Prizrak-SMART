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
    static readonly Color Bg = Color.FromArgb(13, 18, 28);
    static readonly Color Panel = Color.FromArgb(22, 30, 43);
    static readonly Color Panel2 = Color.FromArgb(29, 39, 55);
    static readonly Color Accent = Color.FromArgb(55, 211, 170);
    static readonly Color Muted = Color.FromArgb(151, 165, 184);
    readonly TextBox log = new() { Multiline=true, ReadOnly=true, ScrollBars=ScrollBars.Vertical, Dock=DockStyle.Fill, BackColor=Color.FromArgb(10,15,23), ForeColor=Color.FromArgb(211,222,235), BorderStyle=BorderStyle.None, Font=new Font("Cascadia Mono",9), WordWrap=false };
    readonly Label state = new() { Text="Не настроено", AutoSize=true, ForeColor=Color.Gold, Font=new Font("Segoe UI Semibold",10) };
    readonly NumericUpDown hours = new() { Minimum=1, Maximum=168, Value=24, Width=92, Height=34, Font=new Font("Segoe UI",10), BackColor=Panel2, ForeColor=Color.White, BorderStyle=BorderStyle.FixedSingle };
    readonly NumericUpDown threads = new() { Minimum=1, Maximum=Math.Max(1,Environment.ProcessorCount), Value=Math.Min(8,Math.Max(1,Environment.ProcessorCount)), Width=92, Height=34, Font=new Font("Segoe UI",10), BackColor=Panel2, ForeColor=Color.White, BorderStyle=BorderStyle.FixedSingle };
    readonly Button setup = new() { Text="Установить и проверить", AutoSize=false, Height=44, Width=210 };
    readonly Button start = new() { Text="Запустить обучение", AutoSize=false, Height=44, Width=190, Enabled=false };
    readonly Button stop = new() { Text="Остановить", AutoSize=false, Height=44, Width=130, Enabled=false };
    readonly Button statusBtn = new() { Text="Обновить статус", AutoSize=false, Height=38, Width=150, Enabled=false };
    readonly Button export = new() { Text="Экспортировать модель", AutoSize=false, Height=38, Width=190, Enabled=false };
    Process? worker;
    string? python;
    string ModelRoot => Path.Combine(Root,"tools","smart-model");
    string Work => Path.Combine(ModelRoot,"v13");
    string VenvPython => Path.Combine(Work,".venv","Scripts","python.exe");
    string StateDir => Path.Combine(Work,"aee-state");
    bool busy;

    public ManagerForm()
    {
        Text="Prizrak-SMART AEE Manager";
        Width=1120; Height=820; MinimumSize=new Size(900,680);
        StartPosition=FormStartPosition.CenterScreen;
        BackColor=Bg; ForeColor=Color.White;
        Font=new Font("Segoe UI",9.5f);
        DoubleBuffered=true;

        var root=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=1, RowCount=4, Padding=new Padding(24,20,24,18), BackColor=Bg };
        root.RowStyles.Add(new RowStyle(SizeType.Absolute,112));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute,164));
        root.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute,26));
        
        var hero=new Panel { Dock=DockStyle.Fill, BackColor=Bg, Padding=new Padding(0,0,0,12) };
        var brand=new Label { Text="PRIZRAK  /  SMART", AutoSize=true, Font=new Font("Segoe UI Semibold",10), ForeColor=Accent, Location=new Point(0,0) };
        var title=new Label { Text="Autonomous Evolution", AutoSize=true, Font=new Font("Segoe UI Semibold",23), ForeColor=Color.White, Location=new Point(0,25) };
        var sub=new Label { Text="Локальная лаборатория обучения модели · ветка exp/aee", AutoSize=true, Font=new Font("Segoe UI",10), ForeColor=Muted, Location=new Point(2,70) };
        var pill=new Label { Text="  EXPERIMENTAL  ", AutoSize=true, BackColor=Color.FromArgb(42,65,66), ForeColor=Accent, Font=new Font("Segoe UI Semibold",8.5f), Padding=new Padding(8,6,8,6), Anchor=AnchorStyles.Top|AnchorStyles.Right };
        hero.Controls.AddRange(new Control[]{brand,title,sub,pill});
        hero.Resize+=(_,_)=>pill.Location=new Point(hero.ClientSize.Width-pill.Width,8);

        var actionsCard=Card();
        var actionGrid=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=2, RowCount=2, Padding=new Padding(18), BackColor=Color.Transparent };
        actionGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,58));
        actionGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,42));
        actionGrid.RowStyles.Add(new RowStyle(SizeType.Absolute,52));
        actionGrid.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        var section=SectionTitle("УПРАВЛЕНИЕ ОБУЧЕНИЕМ","Установка среды, запуск эксперимента и экспорт результата");
        actionGrid.Controls.Add(section,0,0); actionGrid.SetColumnSpan(section,2);
        var left=new FlowLayoutPanel { Dock=DockStyle.Fill, FlowDirection=FlowDirection.LeftToRight, WrapContents=false, Padding=new Padding(0,5,0,0), BackColor=Color.Transparent };
        StyleButton(setup,Accent,Bg,true); StyleButton(start,Color.FromArgb(43,119,111),Color.White,true); StyleButton(stop,Color.FromArgb(72,83,101),Color.White,false);
        left.Controls.Add(setup); left.Controls.Add(start); left.Controls.Add(stop);
        var right=new FlowLayoutPanel { Dock=DockStyle.Fill, FlowDirection=FlowDirection.RightToLeft, WrapContents=false, Padding=new Padding(0,8,0,0), BackColor=Color.Transparent };
        StyleButton(statusBtn,Panel2,Color.White,false); StyleButton(export,Panel2,Color.White,false);
        right.Controls.Add(statusBtn); right.Controls.Add(export);
        actionGrid.Controls.Add(left,0,1); actionGrid.Controls.Add(right,1,1);
        actionsCard.Controls.Add(actionGrid);

        var workspace=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=1, RowCount=2, BackColor=Bg };
        workspace.RowStyles.Add(new RowStyle(SizeType.Absolute,112));
        workspace.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        var settings=Card();
        var settingsGrid=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=4, RowCount=2, Padding=new Padding(18,12,18,10), BackColor=Color.Transparent };
        settingsGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,50));
        settingsGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,125));
        settingsGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,50));
        settingsGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,125));
        settingsGrid.RowStyles.Add(new RowStyle(SizeType.Absolute,26));
        settingsGrid.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        settingsGrid.Controls.Add(FieldLabel("ДЛИТЕЛЬНОСТЬ ОБУЧЕНИЯ"),0,0);
        settingsGrid.Controls.Add(FieldLabel("ПОТОКИ CPU"),2,0);
        settingsGrid.Controls.Add(hours,1,1); settingsGrid.Controls.Add(threads,3,1);
        settings.Controls.Add(settingsGrid);
        workspace.Controls.Add(settings,0,0);

        var logCard=Card();
        var logLayout=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=1, RowCount=2, Padding=new Padding(16), BackColor=Color.Transparent };
        logLayout.RowStyles.Add(new RowStyle(SizeType.Absolute,42));
        logLayout.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        var logHead=new Panel { Dock=DockStyle.Fill, BackColor=Color.Transparent };
        var logTitle=SectionTitle("ЖУРНАЛ СОБЫТИЙ","Ход установки, обучение и диагностические сообщения");
        logTitle.Location=new Point(0,0);
        state.Anchor=AnchorStyles.Top|AnchorStyles.Right;
        logHead.Controls.Add(logTitle); logHead.Controls.Add(state);
        logHead.Resize+=(_,_)=>state.Location=new Point(logHead.ClientSize.Width-state.Width,8);
        var logHost=new Panel { Dock=DockStyle.Fill, BackColor=Color.FromArgb(10,15,23), Padding=new Padding(12) };
        logHost.Controls.Add(log);
        logLayout.Controls.Add(logHead,0,0); logLayout.Controls.Add(logHost,0,1);
        logCard.Controls.Add(logLayout);
        workspace.Controls.Add(logCard,0,1);

        var footer=new Label { Text="CLOCK BASELINE PROTECTED   ·   EXPERIMENTAL STATE STORED LOCALLY", AutoSize=true, ForeColor=Color.FromArgb(101,119,140), Font=new Font("Segoe UI Semibold",8), TextAlign=ContentAlignment.MiddleLeft, Dock=DockStyle.Fill };
        root.Controls.Add(hero,0,0); root.Controls.Add(actionsCard,0,1); root.Controls.Add(workspace,0,2); root.Controls.Add(footer,0,3);
        Controls.Add(root);

        setup.Click += async (_,_) => await SetupAsync();
        start.Click += async (_,_) => await StartAsync();
        stop.Click += (_,_) => StopWorker();
        statusBtn.Click += async (_,_) => await RunStatusAsync();
        export.Click += async (_,_) => await ExportAsync();
        Log("Менеджер готов. Выбери «Установить и проверить» для подготовки среды.");
        Log("Рабочая папка: "+Root);
    }

    static Panel Card() => new() { Dock=DockStyle.Fill, BackColor=Panel, Padding=new Padding(1), Margin=new Padding(0,0,0,12) };
    static Label SectionTitle(string title,string subtitle)
    {
        var p=new Panel { Dock=DockStyle.Fill, BackColor=Color.Transparent };
        p.Controls.Add(new Label { Text=title, AutoSize=true, Font=new Font("Segoe UI Semibold",10), ForeColor=Color.White, Location=new Point(0,0) });
        p.Controls.Add(new Label { Text=subtitle, AutoSize=true, Font=new Font("Segoe UI",8.5f), ForeColor=Muted, Location=new Point(0,22) });
        return new Label { Text=title+"     "+subtitle, AutoSize=true, Font=new Font("Segoe UI",9), ForeColor=Color.White, Padding=new Padding(0,4,0,0) };
    }
    static Label FieldLabel(string text) => new() { Text=text, AutoSize=true, ForeColor=Muted, Font=new Font("Segoe UI Semibold",8), TextAlign=ContentAlignment.MiddleLeft, Dock=DockStyle.Fill };
    static void StyleButton(Button b,Color back,Color fore,bool bold)
    {
        b.BackColor=back; b.ForeColor=fore; b.FlatStyle=FlatStyle.Flat; b.FlatAppearance.BorderSize=0;
        b.Font=new Font("Segoe UI Semibold",9.5f,bold?FontStyle.Bold:FontStyle.Regular);
        b.Cursor=Cursors.Hand; b.Margin=new Padding(0,0,9,0);
        b.Padding=new Padding(12,0,12,0);
        b.FlatAppearance.MouseOverBackColor=ControlPaint.Light(back,0.08f);
        b.FlatAppearance.MouseDownBackColor=ControlPaint.Dark(back,0.08f);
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
        // Use a helper file instead of an inline -c expression: Windows command-line
        // quoting strips nested SQL quotes and can turn the probe into invalid Python.
        var probePath=Path.Combine(Work,"aee_state_probe.py");
        var probeCode="""
import sqlite3
from pathlib import Path

root = Path("aee-state")
history = root / "history.sqlite"
optuna = root / "optuna-v2.sqlite"
history_trials = 0
optuna_trials = 0

if history.exists():
    with sqlite3.connect(history) as db:
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trials_v2'"
        ).fetchone()
        if exists:
            history_trials = db.execute("SELECT COUNT(*) FROM trials_v2").fetchone()[0]

if optuna.exists():
    with sqlite3.connect(optuna) as db:
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trials'"
        ).fetchone()
        if exists:
            optuna_trials = db.execute("SELECT COUNT(*) FROM trials").fetchone()[0]

print(f"AEE_HAS_STATE={history_trials > 0 or optuna_trials > 0}")
print(f"HISTORY_TRIALS={history_trials}")
print(f"OPTUNA_TRIALS={optuna_trials}")
""";
        await File.WriteAllTextAsync(probePath,probeCode);
        var hasState=false;
        try {
            var output=await CaptureAsync(VenvPython,"aee_state_probe.py",Work);
            hasState=output.Contains("AEE_HAS_STATE=True",StringComparison.OrdinalIgnoreCase);
            Log(hasState ? "Найдено существующее состояние обучения — продолжение." : "Обучающих trial нет — запускаю первое обучение без --resume.");
            Log(output.Trim());
        } catch(Exception ex) {
            Log("Не удалось определить состояние обучения: "+ex.Message);
            MessageBox.Show(this,"Не удалось безопасно определить состояние AEE. Обучение не запущено.","Проверка состояния",MessageBoxButtons.OK,MessageBoxIcon.Warning);
            return;
        }
        var args=$"auto_evolve.py --hours {(int)hours.Value} --threads {(int)threads.Value} --state aee-state"+(hasState?" --resume":"");
        await RunWorkerAsync(args,hasState?"Продолжение обучения":"Первый запуск обучения");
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
    async Task<string> CaptureAsync(string file,string args,string cwd)
    {
        using var p=new Process { StartInfo=new ProcessStartInfo { FileName=file,Arguments=args,WorkingDirectory=cwd,UseShellExecute=false,RedirectStandardOutput=true,RedirectStandardError=true,CreateNoWindow=true } };
        p.Start();
        var outputTask=p.StandardOutput.ReadToEndAsync();
        var errorTask=p.StandardError.ReadToEndAsync();
        await p.WaitForExitAsync();
        var output=await outputTask; var error=await errorTask;
        if(p.ExitCode!=0) throw new Exception(error.Length>0?error:output);
        return output+"\n"+error;
    }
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