# mcmod_connect_write: part of bin/moe_cache_connect.py (agent settings writers, backups, config targets, merges; CLEANUP-1709 P1), run into its globals
def agent_limits_line (ctx ):
    """LAUNCHER-1464 (trap 15): the limits the agent settings set, said once (they cut a long answer without the user setting anything)."""
    return (f"moe-cache: the agent settings give the client a {agent_window (ctx )}-token window (the server's {ctx } minus 12.5 %, so it compacts before "
    f"llama-server refuses) and cap one answer at {agent_output (ctx )} tokens (a quarter of the context, at most 32768): a longer answer is cut; "
    "raise the client's output limit if a thinking model needs more")



def opencode_header_timeout (ctx ):
    """OpenCode waits headerTimeout ms (default 300000, 5 min) for a reply to start. A first turn that fills a 64k window took 289 s on the PC
    (RESULTS 64), longer at 128k+, so for windows of 64k and more connect sets 30 min; None keeps OpenCode's default (scout 14, opencode.ai docs)."""
    return 1800000 if ctx and int (ctx )>=65536 else None 


def opencode_config_target (cfg ):
    """The global opencode.json to write, and warnings. OpenCode (and OpenCode Desktop, whose server reads the same global folder) merges config.json,
    opencode.json, then opencode.jsonc, later files winning, and creates opencode.jsonc on first run: write into that one when it is plain JSON,
    else into opencode.json and warn if the .jsonc sets its own model. OPENCODE_CONFIG (a file merged after these) is reported too."""
    warn =[]
    jc =os .path .splitext (cfg )[0 ]+".jsonc"
    if os .path .isfile (jc ):
        try :
            text =open (jc ,encoding ="utf-8-sig").read ()# utf-8-sig: a BOM (Notepad) must not break json.loads
        except UnicodeDecodeError :
        # a UTF-16 file (PowerShell 5.1 '>') cannot be read here at all: fall back to opencode.json, the .jsonc is not edited
            warn .append (f"{jc } is not UTF-8 (save it as UTF-8); OpenCode merges it after {os .path .basename (cfg )}, so its settings win")
        else :
            try :
                json .loads (text )
                cfg =jc 
            except ValueError :
                if '"model"'in text :
                    warn .append (f"{jc } (has comments, so it is not edited here) sets its own \"model\" and wins over {os .path .basename (cfg )}: "
                    "change it there to moe-cache/NAME, or paste the block 'moe_cache.py connect opencode' prints")
    if os .environ .get ("OPENCODE_CONFIG"):
        warn .append (f"OPENCODE_CONFIG={os .environ ['OPENCODE_CONFIG']} is merged after this file and wins where they differ")
    return cfg ,warn 


HERMES_MARK =os .path .join (_mc.CACHE_DIR ,"hermes-connected.json")# {config.yaml path: the base URL connect last set}


def hermes_connected (h ,base ):
    """Remember that connect set this base URL in this Hermes config, so a later connect can tell its own setting from a local server the user set up themselves."""
    try :
        r =_mc.subprocess .run ([h ,"config","path"],capture_output =True ,text =True ,encoding ="utf-8",errors ="replace",timeout =60 )
        path =(r .stdout .strip ().splitlines ()or [""])[-1 ].strip ()if r .returncode ==0 else ""
        if not path :
            return 
        try :
            marks =json .load (open (HERMES_MARK ,encoding ="utf-8-sig"))
            marks =marks if isinstance (marks ,dict )else {}
        except (OSError ,ValueError ):
            marks ={}
        marks [path ]=base 
        os .makedirs (_mc.CACHE_DIR ,exist_ok =True )
        tmp =stage_private (HERMES_MARK ,json .dumps (marks ))
        os .replace (tmp ,HERMES_MARK )
    except (OSError ,_mc.subprocess .SubprocessError ):
        pass 


HERMES_KEY_ENV ="MOE_CACHE_API_KEY"# the variable in Hermes' own .env that config.yaml's model.api_key points at


def hermes_env_file (h ):
    """Hermes' .env (next to its config.yaml, where Hermes loads its own keys from), or None when `hermes config path` does not answer."""
    try :
        r =_mc.subprocess .run ([h ,"config","path"],capture_output =True ,text =True ,encoding ="utf-8",errors ="replace",timeout =60 )
        path =(r .stdout .strip ().splitlines ()or [""])[-1 ].strip ()if r .returncode ==0 else ""
    except (OSError ,_mc.subprocess .SubprocessError ):
        return None 
    return os .path .join (os .path .dirname (path ),".env")if path else None 


def put_env_line (env_file ,name ,value ):
    """AGENTS-036: set NAME=value in a .env file (mode 0600, other lines kept, one line for NAME) without the value ever being on a command line."""
    try :
        lines =open (env_file ,encoding ="utf-8").read ().splitlines ()
    except FileNotFoundError :
        lines =[]# no .env yet: ours is the first line
    except (OSError ,UnicodeDecodeError )as e :
    # LAUNCHER-1429 #16 (R22): an .env that exists but cannot be read (permissions, not UTF-8) used to count as empty and was REPLACED by our one line, which lost the
    # user's other keys. Nothing is written now.
        raise SystemExit (f"{env_file } exists but cannot be read ({type (e ).__name__ }: {e }); nothing was changed, so your other settings in it are safe. "
        f"Fix the file (or its permissions) and run the command again, or add {name }=... to it by hand.")
    shown =value if re .fullmatch (r"[A-Za-z0-9._~+/=:@-]+",value )else '"'+value .replace ("\\","\\\\").replace ('"','\\"')+'"'
    mine =re .compile (r"\s*(export\s+)?"+re .escape (name )+r"\s*=")
    out ,done =[],False 
    for l in lines :
        if mine .match (l ):
            if not done :
                out .append (f"{name }={shown }")
            done =True 
        else :
            out .append (l )
    if not done :
        out .append (f"{name }={shown }")
    write_private (env_file ,"\n".join (out )+"\n")


def hermes_backup (h ):
    """Before 'hermes config set' replaces the main model: copy config.yaml to config.yaml.bak and describe the model it had. A backup is never overwritten:
    when config.yaml.bak exists the copy gets a time stamp (config.yaml.bak.YYYYmmdd-HHMMSS). Nothing is copied when the config is our own setting from an earlier
    connect (this base URL was recorded by it) and a backup exists: a second connect must not bury the user's own setup, e.g. OpenRouter, under ours.
    Returns (backup path, "provider P, model M, URL U") or (None, "") when nothing was kept."""
    def get (k ):
        r =_mc.subprocess .run ([h ,"config","get",k ],capture_output =True ,text =True ,encoding ="utf-8",errors ="replace",timeout =60 )
        return r .stdout .strip ()if r .returncode ==0 else ""
    try :
        r =_mc.subprocess .run ([h ,"config","path"],capture_output =True ,text =True ,encoding ="utf-8",errors ="replace",timeout =60 )
        path =(r .stdout .strip ().splitlines ()or [""])[-1 ].strip ()if r .returncode ==0 else ""
        old ={k :get ("model."+k )for k in ("provider","default","base_url")}
    except (OSError ,_mc.subprocess .SubprocessError ):
        return None ,""
    if not path or not os .path .isfile (path ):
        return None ,""
    try :
        marks =json .load (open (HERMES_MARK ,encoding ="utf-8-sig"))
    except (OSError ,ValueError ):
        marks ={}
    ours =isinstance (marks ,dict )and old ["provider"]=="custom"and marks .get (path )==old ["base_url"]
    if ours and glob .glob (glob .escape (path )+".bak*"):
        return None ,""
    bak =path +".bak"
    if os .path .lexists (bak ):
        bak =f"{path }.bak.{time .strftime ('%Y%m%d-%H%M%S')}"
        n =1 
        while os .path .lexists (bak ):
            n +=1 
            bak =f"{path }.bak.{time .strftime ('%Y%m%d-%H%M%S')}-{n }"
    copy_private (path ,bak )# it may hold the old provider's key: private from the first byte
    return bak ,f"provider {old ['provider']or '(not set)'}, model {old ['default']or '(not set)'}, URL {old ['base_url']or '(not set)'}"


def claude_env (url ,model ,api_key ):
    """The environment Claude Code needs to talk to llama-server's Anthropic-compatible endpoint (/v1/messages, also accepts count_tokens; checked
    on llama.cpp b11966, Windows PC 2026-10-29: 200 with x-api-key and with Authorization: Bearer). ANTHROPIC_AUTH_TOKEN is sent as Bearer and does
    not trigger Claude Code's 'use this API key?' question. The base URL has no /v1: Claude Code adds /v1/messages itself."""
    env ={"ANTHROPIC_BASE_URL":url .rstrip ("/"),"ANTHROPIC_AUTH_TOKEN":api_key or "none"}# Claude Code wants some token even for a server without a key
    env ["ANTHROPIC_MODEL"]=model 
    env ["CLAUDE_CODE_ATTRIBUTION_HEADER"]="0"# a block at the start of the system prompt changes per request, so llama-server would read the whole prompt again each turn
    env ["ANTHROPIC_SMALL_FAST_MODEL"]=model # its background calls (titles, summaries) would otherwise ask for a Haiku the server does not have
    return env 


RUN_AGENTS =("claude","opencode","codex")
RUN_KEY_VAR ="MOE_CACHE_API_KEY"


def agent_run_spec (agent ,url ,names ,ctx ,api_key ):
    """AGENTS-865: (extra command-line arguments, environment variables) that start `agent` against the server at `url` with NO config file written: everything
    lives in the child's environment (and in `-c` overrides that hold no key), so the key never reaches a file or a command line. names = the served model names, first = the default.
      claude   : claude_env (ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN, ...)
      opencode : OPENCODE_CONFIG_CONTENT = the same provider entry `connect opencode --write` would put in opencode.json (OpenCode merges this variable over its files)
      codex    : -c overrides for the moe-cache provider; the key is named by env_key and read from MOE_CACHE_API_KEY
    From the agents' own docs, same shapes as the --write paths; not run against the real agents by this code's tests (they use a fake agent)."""
    name =names [0 ]
    base =url .rstrip ("/")+"/v1"
    if agent =="claude":
        return [],claude_env (url ,name ,api_key )
    if agent =="opencode":
        entry ={"npm":"@ai-sdk/openai-compatible","name":"moe-cache",
        "options":dict ({"baseURL":base },**({"apiKey":api_key }if api_key else {}),**({"headerTimeout":opencode_header_timeout (ctx )}if opencode_header_timeout (ctx )else {})),
        "models":{n :{"name":n ,"tool_call":True ,"limit":{"context":ctx ,"output":agent_output (ctx )}}for n in names }}
        cfg ={"$schema":"https://opencode.ai/config.json","provider":{"moe-cache":entry },"model":f"moe-cache/{name }"}
        return [],{"OPENCODE_CONFIG_CONTENT":json .dumps (cfg )}
    if agent =="codex":
        q =json .dumps 
        args =["-c",f"model={q (name )}","-c",'model_provider="moe-cache"',"-c",f"model_context_window={agent_window (ctx )}","-c",'web_search="disabled"',
        "-c",'model_providers.moe-cache.name="moe-cache"',"-c",f"model_providers.moe-cache.base_url={q (base )}","-c",'model_providers.moe-cache.wire_api="responses"']
        env ={}
        if api_key :
            args +=["-c",f"model_providers.moe-cache.env_key={q (RUN_KEY_VAR )}"]
            env [RUN_KEY_VAR ]=api_key 
        return args ,env 
    raise ValueError (agent )


def claude_snippets (env ,ctx ,hide_key =False ):
    shown ={k :(KEY_HINT if hide_key and k =="ANTHROPIC_AUTH_TOKEN"and v !="none"else v )for k ,v in env .items ()}
    return "\n".join (["  Claude Code, bash / zsh (this terminal only):"]+[f"    export {k }={json .dumps (v )}"for k ,v in shown .items ()]
    +["  Claude Code, PowerShell (this window only):"]+[f"    $env:{k } = {json .dumps (v )}"for k ,v in shown .items ()]
    +[f"  then run: claude   (context {ctx }: Claude Code's own system prompt is long; the server should run with --agent or --ctx 65536 or more)"])


def claude_backup_path (cfg ):
    """Where the first backup of a Claude Code settings file is kept: ~/.cache/moe-cache/backups, not beside it. The project file lives in a repository
    folder and its backup can hold the user's own ANTHROPIC key: a .bak next to it would be committed by a blanket add."""
    import hashlib 
    real =os .path .realpath (cfg )
    return os .path .join (_mc.CACHE_DIR ,"backups",hashlib .sha1 (real .encode ("utf-8","replace")).hexdigest ()[:12 ]+"-"+os .path .basename (real )+".bak")


def write_claude_settings (cfg ,env ):
    """Merge env into the "env" object of a Claude Code settings file (project-local by default), private file (it holds the key). The first version of an
    existing file is kept (claude_backup_path); returns that backup's path, None when there is none."""
    cfg =os .path .realpath (cfg )
    data ,eol ,bak ={},"\n",None 
    if os .path .isfile (cfg ):
        try :
            data =json .load (open (cfg ,encoding ="utf-8-sig"))
        except ValueError :
            raise SystemExit (f"{cfg } is not plain JSON: add the lines printed by 'moe_cache.py connect claude' by hand")
        if not isinstance (data ,dict ):
            raise SystemExit (f"{cfg } does not hold a JSON object")
        eol =file_eol (cfg )
        bak =claude_backup_path (cfg )
        if not os .path .isfile (bak ):
            os .makedirs (os .path .dirname (bak ),mode =0o700 ,exist_ok =True )
            copy_private (cfg ,bak )# the first backup is kept: a second connect does not replace what the user had; private from the first byte
    cur =data .get ("env")if isinstance (data .get ("env"),dict )else {}
    cur .update (env )
    data ["env"]=cur 
    write_private (cfg ,json_text (data ),eol )
    return bak 


def gitignore_settings_local (folder ):
    """AGENTS-714: .claude/settings.local.json holds the API key; in a git project it is added to .gitignore when no line already covers it.
    Returns True when a line was added. Never touches a folder that is not a git project."""
    if not os .path .isdir (os .path .join (folder ,".git")):
        return False 
    gi =os .path .join (folder ,".gitignore")
    try :
        old =open (gi ,encoding ="utf-8").read ()if os .path .isfile (gi )else ""
    except OSError :
        return False 
    names =(".claude/settings.local.json","/.claude/settings.local.json","settings.local.json",".claude/","/.claude/",".claude","/.claude",".claude/*")
    if any (l .strip ()in names for l in old .splitlines ()):
        return False 
    try :
        with open (gi ,"a",encoding ="utf-8")as f :
            f .write ((""if not old or old .endswith ("\n")else "\n")+".claude/settings.local.json\n")
    except OSError :
        return False 
    return True 


def project_folder_hint (cwd ):
    """A warning when cwd is a sub-folder of a project (a parent holds .git or .claude) and has no .claude of its own: Claude Code started in the project root
    would not read a settings file written here. None otherwise."""
    if os .path .isdir (os .path .join (cwd ,".claude")):
        return None 
    d =os .path .dirname (cwd )
    while d and d !=os .path .dirname (d ):
        if os .path .isdir (os .path .join (d ,".git"))or os .path .isdir (os .path .join (d ,".claude")):
            return (f"this folder is inside the project {d }: Claude Code started there does not read {os .path .join (cwd ,'.claude')}; "
            f"run the command from {d } (or give --config {os .path .join (d ,'.claude','settings.local.json')}) to cover the whole project")
        d =os .path .dirname (d )
    return None 


    # ---- connect: Codex CLI, Pi, OpenClaw, Aider, Qwen Code ----
    # Formats read from each agent's own docs on 2026-11-03 (links in docs/guides/agents.md). Every writer keeps the first backup as .bak, never replaces it,
    # writes the file private (it holds the API key) and refuses a file that is not the expected format instead of guessing.

QWEN_KEY_VAR ="MOE_CACHE_API_KEY"
CODEX_BEGIN ="# >>> moe-cache (written by 'moe_cache.py connect codex'; remove this block to undo)"
CODEX_END ="# <<< moe-cache"
CODEX_TOP =("model","model_provider","model_context_window","web_search")
AIDER_MARK ="# written by 'moe_cache.py connect aider'; delete this file to undo. Run: aider --config THIS_FILE"


KEY_HINT ="<your API key: python3 bin/moe_cache.py key>"# shown in a preview instead of the key (terminal scrollback, logs, shared screens)


def agent_window (ctx ):
    """The window handed to an agent: the server's context minus 12.5 % headroom (docs/guides/agents.md 'Keep the agent's own context limit below the
    server's'), in whole 1024s, so the agent's own compaction starts before llama-server refuses a request. 65536 -> 57344."""
    return max (4096 ,(int (ctx )-int (ctx )//8 )//1024 *1024 )


def agent_output (ctx ):
    return min (32768 ,max (4096 ,int (ctx )//4 ))


def bak_path (cfg ):
    """Where the first backup of cfg lives: next to the real file (a symlinked config is a link into a dotfiles repo or a store: the backup belongs beside what is replaced)."""
    return os .path .realpath (cfg )+".bak"


def copy_private (src ,dst ):
    """Copy src's bytes to dst, created exclusively with mode 0600, so a backup is private from the first byte (shutil.copy2 would first give it
    the source's mode, which may be world-readable while the file can hold a key). No copystat: the mtime of the copy is the copy's own.
    OSError when dst exists (the callers only copy when the name is free); the half-written file is removed on error."""
    fd =os .open (dst ,os .O_WRONLY |os .O_CREAT |os .O_EXCL |getattr (os ,"O_BINARY",0 ),0o600 )
    try :
        with os .fdopen (fd ,"wb")as out ,open (src ,"rb")as f :
            shutil .copyfileobj (f ,out )
    except BaseException :
        try :
            os .unlink (dst )
        except OSError :
            pass 
        raise 
    return dst 


def keep_first_backup (cfg ):
    """Copy an existing file to cfg.bak unless a backup is already there (the first one is the user's own setup). A symlink is followed: the backup sits beside the
    real file, which is also the one write_private replaces. Returns the backup path, None when there was nothing to copy."""
    cfg =os .path .realpath (cfg )
    if os .path .isfile (cfg )and not os .path .isfile (cfg +".bak"):
        copy_private (cfg ,cfg +".bak")# private from the first byte (a copy2 + chmod pair leaves the source's mode in between)
    elif os .path .isfile (cfg ):
        keep_numbered_backup (cfg )
    return cfg +".bak"if os .path .isfile (cfg +".bak")else None 


NUMBERED_BACKUPS =5 


def keep_numbered_backup (cfg ):
    """AGENTS-714: besides the first backup (.bak), the file as it was before this write is kept as cfg.bak.1, .2, ... when it differs from the newest copy
    (the last NUMBERED_BACKUPS stay), so a second connect that changed something can be walked back. Returns the new path, None when nothing was copied."""
    nums =sorted ((int (m .group (1 )),f )for f in glob .glob (glob .escape (cfg )+".bak.*")for m in [re .search (r"\.bak\.(\d+)$",f )]if m )
    newest =nums [-1 ][1 ]if nums else cfg +".bak"
    try :
        if open (newest ,"rb").read ()==open (cfg ,"rb").read ():
            return None 
    except OSError :
        return None 
    new =f"{cfg }.bak.{(nums [-1 ][0 ]+1 )if nums else 1 }"
    copy_private (cfg ,new )# private from the first byte (a copy2 + chmod pair leaves the source's mode in between)
    for _n ,f in nums [:max (0 ,len (nums )+1 -NUMBERED_BACKUPS )]:
        try :
            os .unlink (f )
        except OSError :
            pass 
    return new 


def agent_config_paths (agent ,config =None ):
    """The files `connect AGENT --write` changes by default (for --undo); the second one of aider is its model metadata file."""
    home =os .path .expanduser ("~")
    if config :
        cfg =config 
    elif agent =="codex":
        cfg =os .path .join (os .environ .get ("CODEX_HOME")or os .path .join (home ,".codex"),"config.toml")
    elif agent =="pi":
        cfg =os .path .join (os .environ .get ("PI_CODING_AGENT_DIR")or os .path .join (home ,".pi","agent"),"models.json")
    elif agent =="openclaw":
        cfg =os .path .join (home ,".openclaw","openclaw.json")
    elif agent =="qwen":
        cfg =os .path .join (home ,".qwen","settings.json")
    elif agent =="aider":
        cfg =os .path .join (home ,".aider.moe-cache.conf.yml")
    elif agent =="claude":
        cfg =os .path .join (os .getcwd (),".claude","settings.local.json")
    else :
        cfg =opencode_config_target (os .path .join (os .environ .get ("XDG_CONFIG_HOME")or os .path .join (home ,".config"),"opencode","opencode.json"))[0 ]
    out =[cfg ]
    if agent =="pi":
        out .append (os .path .join (os .path .dirname (cfg ),"settings.json"))
    if agent =="aider":
        out .append (os .path .join (os .path .dirname (os .path .abspath (cfg )),".aider.moe-cache.model.metadata.json"))
    return out 


def connect_undo (a ):
    """connect AGENT --undo: put back what the agent's config was before the first connect (the .bak copy; Claude Code's lives in the cache folder), or, with no
    backup, remove what connect added where that is exact (Codex's marked block; Aider's files, which connect made). The file as it is now is kept first
    as cfg.undone so nothing is lost. Hermes keeps its own config: the .bak path is in the message connect printed."""
    if a .agent =="hermes":
        raise SystemExit ("moe-cache: Hermes: copy config.yaml.bak (kept beside Hermes' config.yaml by connect) back over config.yaml; `hermes config path` shows where it is")
    n =0 
    for cfg in agent_config_paths (a .agent ,a .config ):
        real =os .path .realpath (cfg )
        bak =claude_backup_path (cfg )if a .agent =="claude"else real +".bak"
        if os .path .isfile (bak ):
            if os .path .isfile (real ):
                shutil .copy2 (real ,real +".undone")
            shutil .copy2 (bak ,real )
            _mc.say (f"moe-cache: {a .agent }: {real } is the file from before the first connect again (from {bak }); the file as it was is kept as {real }.undone")
            n +=1 
        elif a .agent =="aider"and os .path .isfile (real ):
            os .replace (real ,real +".undone")
            _mc.say (f"moe-cache: aider: {real } moved to {real }.undone (connect had made it)")
            n +=1 
        elif a .agent =="codex"and os .path .isfile (real )and CODEX_BEGIN in open (real ,encoding ="utf-8").read ():
            text =open (real ,encoding ="utf-8").read ()
            shutil .copy2 (real ,real +".undone")
            b =text .index (CODEX_BEGIN )
            e =text .find (CODEX_END ,b )
            e =len (text )if e <0 else (text .find ("\n",e )+1 or len (text ))
            write_private (real ,text [:b ]+text [e :])
            _mc.say (f"moe-cache: codex: the moe-cache block is removed from {real }; the file as it was is kept as {real }.undone (top-level model lines connect added may stay: check model_provider)")
            n +=1 
    if not n :
        _mc.say (f"moe-cache: {a .agent }: nothing to undo: no backup and no marked block for {', '.join (agent_config_paths (a .agent ,a .config ))}",err =True )
        return 1 
    return 0 


def file_eol (cfg ):
    """The line end of the existing file: CRLF when it uses Windows line ends (a rewrite keeps them), else LF."""
    try :
        with open (cfg ,"rb")as f :
            return "\r\n"if b"\r\n"in f .read ()else "\n"
    except OSError :
        return "\n"


def json_text (data ):
    """The text of a JSON config we write: indent 2, non-ASCII kept as it is (a model or folder name stays readable), a final newline."""
    try :
        return json .dumps (data ,indent =2 ,ensure_ascii =False ,allow_nan =False )+"\n"
    except ValueError as e :
        raise SystemExit (f"cannot write the config: it holds a value JSON does not allow ({e }); nothing written")


def stage_private (cfg ,text ,eol ="\n"):
    """Write text (UTF-8, `eol` line ends) to a temporary file of its own beside cfg, mode 0600, flushed to disk; returns its path. Never through a planted link."""
    tmp =f"{cfg }.{os .getpid ()}.tmp"
    if os .path .lexists (tmp ):
        os .unlink (tmp )
    fd =os .open (tmp ,os .O_WRONLY |os .O_CREAT |os .O_EXCL |getattr (os ,"O_NOFOLLOW",0 ),0o600 )
    try :
        with os .fdopen (fd ,"w",encoding ="utf-8",newline ="")as f :
            f .write (text if eol =="\n"else text .replace ("\n",eol ))
            f .flush ()
            os .fsync (f .fileno ())
    except BaseException :
        try :
            os .unlink (tmp )
        except OSError :
            pass 
        raise 
    return tmp 


def write_private (cfg ,text ,eol ="\n"):
    """Replace cfg with text: mode 0600 (the file holds the API key), through a temporary file. A symlinked cfg keeps being a link: the file it points at is replaced."""
    cfg =os .path .realpath (cfg )
    os .makedirs (os .path .dirname (cfg )or ".",exist_ok =True )
    tmp =stage_private (cfg ,text ,eol )
    try :
        os .replace (tmp ,cfg )
    except BaseException :
        try :
            os .unlink (tmp )
        except OSError :
            pass 
        raise 


def load_json_object (cfg ,agent ,kind ="config"):
    """The JSON object in cfg ({} when the file is missing); SystemExit naming the file when it is not plain JSON or not an object."""
    if not os .path .isfile (cfg ):
        return {}
    try :
        data =json .load (open (cfg ,encoding ="utf-8-sig"))
    except ValueError :
        raise SystemExit (f"{cfg } is not plain JSON (comments? JSON5?): nothing written; add the settings printed by 'moe_cache.py connect {agent }' by hand")
    if not isinstance (data ,dict ):
        raise SystemExit (f"{cfg } is not a {kind } object: nothing written; add the settings printed by 'moe_cache.py connect {agent }' by hand")
    return data 


def want_dict (data ,path ,cfg ,agent ):
    """data[path[0]][path[1]]... as a dict, created when missing; SystemExit when something on the way is not an object."""
    cur =data 
    for k in path :
        nxt =cur .setdefault (k ,{})
        if not isinstance (nxt ,dict ):
            raise SystemExit (f"{cfg }: '{'.'.join (path )}' is not an object (it is a {type (nxt ).__name__ }): nothing written; "
            f"add the settings printed by 'moe_cache.py connect {agent }' by hand")
        cur =nxt 
    return cur 


def model_rows (base ,names ,ctx ,key ,reasoning =False ):
    """Pi's models.json and OpenClaw's models.providers entry share this shape (pi.dev models docs; docs.openclaw.ai custom providers):
    baseUrl, api, apiKey, models[{id, name, reasoning, input, contextWindow, maxTokens}]."""
    return {"baseUrl":base ,"api":"openai-completions","apiKey":key or "none",
    "models":[{"id":n ,"name":n ,"reasoning":bool (reasoning ),"input":["text"],"contextWindow":agent_window (ctx ),"maxTokens":agent_output (ctx )}for n in names ]}


def qwen_entries (base ,names ,ctx ):
    """Qwen Code's modelProviders.openai entries (envKey NAMES the variable; the key itself goes in settings.json's env block)."""
    return [{"id":n ,"name":n ,"envKey":QWEN_KEY_VAR ,"baseUrl":base ,"generationConfig":{"contextWindowSize":agent_window (ctx )}}for n in names ]


def codex_blocks (base ,name ,ctx ,key ):
    """(top-level block, provider table block) for ~/.codex/config.toml. Codex speaks the Responses API (wire_api "responses" is the only value),
    which llama-server answers on /v1/responses; web_search is turned off because that tool is not a function tool and llama-server answers 400
    to it ('type' of tool must be 'function')."""
    q =json .dumps 
    top =[CODEX_BEGIN ,f"model = {q (name )}",'model_provider = "moe-cache"',f"model_context_window = {agent_window (ctx )}",'web_search = "disabled"',CODEX_END ]
    tab =[CODEX_BEGIN ,"[model_providers.moe-cache]",'name = "moe-cache"',f"base_url = {q (base )}",'wire_api = "responses"']
    if key :
        tab .append (f"experimental_bearer_token = {q (key )}")
    return "\n".join (top )+"\n","\n".join (tab +[CODEX_END ])+"\n"


def codex_merge (text ,top ,tab ):
    """Merge the two blocks into the text of config.toml: older blocks of ours are dropped, top-level keys of the same names that the user had
    are commented out ('#moe-cache-off# ' prefix, so they can be restored by hand), the keys go to the top and the table to the end.
    SystemExit when the user already defines the moe-cache provider themselves."""
    out ,skipping =[],False 
    for ln in text .splitlines ():
        if ln .startswith ("# >>> moe-cache"):
            skipping =True 
        elif skipping and ln .startswith ("# <<< moe-cache"):
            skipping =False 
        elif not skipping :
            out .append (ln )
    if skipping :
        raise SystemExit ("config.toml has a moe-cache block without its end line: nothing written; fix or remove it")
    body ="\n".join (out )
    if re .search (r'^\s*\[\s*model_providers\s*\.\s*"?moe-cache"?\s*\]',body ,re .M )or re .search (r"^\s*model_providers\s*=",body ,re .M ):
        raise SystemExit ("config.toml already defines [model_providers.moe-cache] (or model_providers inline) outside our block: nothing written; "
        "edit it by hand with the settings printed by 'moe_cache.py connect codex'")
    res ,in_top =[],True 
    for ln in out :
        if ln .lstrip ().startswith ("["):
            in_top =False 
        if in_top and re .match (r"^(%s)\s*="%"|".join (CODEX_TOP ),ln ):
            ln ="#moe-cache-off# "+ln 
        res .append (ln )
    rest ="\n".join (res ).strip ("\n")
    return top +("\n"+rest +"\n"if rest else "")+"\n"+tab 


def connect_extra (a ,name ,ctx ,base ,names ):
    """connect codex|pi|openclaw|aider|qwen: print the settings, or with --write merge them into the agent's config."""
    key =a .api_key 
    shown =key if a .write else (KEY_HINT if key else None )# a preview goes to terminals and logs
    win =agent_window (ctx )
    home =os .path .expanduser ("~")
    q =json .dumps 

    def block (title ,obj ):
        return f"  {title }\n    "+json .dumps (obj ,indent =2 ).replace ("\n","\n    ")

    def done (who ,cfg ,extra =""):
        return (f"{who } uses {name } at {base } (context {win } of the server's {ctx }); config {cfg }"+(" (old file: .bak)"if os .path .isfile (bak_path (cfg ))else "")+extra )
    if a .agent =="codex":
        cfg =a .config or os .path .join (os .environ .get ("CODEX_HOME")or os .path .join (home ,".codex"),"config.toml")
        top ,tab =codex_blocks (base ,name ,ctx ,shown )
        if not a .write :
            _mc.say (f"  Codex CLI, {cfg }:\n"+"\n".join ("    "+l for l in (top +tab ).splitlines ()))
            _mc.say (f"apply with: moe_cache.py connect codex --write  (merges into {cfg }; then run: codex)")
            return 0 
        try :
            import tomllib # Python 3.11+: the old file must parse, and so must the new one
        except ImportError :
            tomllib =None 
        if tomllib is None :
            raise SystemExit (f"moe-cache: writing {cfg } needs Python 3.11 or newer (this is {sys .version_info [0 ]}.{sys .version_info [1 ]}): the merged file is checked as TOML there, and without the "
            "check a config Codex refuses to start with could be written. Nothing written. Add the settings printed by 'moe_cache.py connect codex' by hand, "
            "or run connect with a newer Python.")
        old ,eol ="","\n"
        if os .path .isfile (cfg ):
            try :
                raw =open (cfg ,"rb").read ().decode ("utf-8")
            except UnicodeDecodeError :
                raise SystemExit (f"{cfg } is not UTF-8 text: nothing written; add the settings printed by 'moe_cache.py connect codex' by hand")
            eol ="\r\n"if "\r\n"in raw else "\n"
            old =raw .replace ("\r\n","\n")
        if tomllib and old :
            try :
                tomllib .loads (old )
            except ValueError as e :
                raise SystemExit (f"{cfg } is not valid TOML ({e }): nothing written; add the settings printed by 'moe_cache.py connect codex' by hand")
        new =codex_merge (old ,top ,tab )
        if tomllib :
            try :
                got =tomllib .loads (new )
            except ValueError as e :
                raise SystemExit (f"{cfg }: the merged file would not be valid TOML ({e }): nothing written; add the settings printed by 'moe_cache.py connect codex' by hand")
            if got .get ("model_provider")!="moe-cache"or got .get ("model")!=name :
                raise SystemExit (f"{cfg }: could not place the settings at the top level: nothing written; add the settings printed by 'moe_cache.py connect codex' by hand")
        keep_first_backup (cfg )
        write_private (cfg ,new ,eol )
        _mc.say ("Codex CLI now "+done ("",cfg ,"; run: codex").lstrip ())
        if re .search (r"^\s*profile\s*=",old ,re .M ):
            _mc.say ("moe-cache: warning: config.toml sets a 'profile': keys in that profile win over the ones just written",err =True )
        return 0 
    if a .agent =="pi":
        d =os .environ .get ("PI_CODING_AGENT_DIR")or os .path .join (home ,".pi","agent")
        cfg =a .config or os .path .join (d ,"models.json")
        settings =os .path .join (os .path .dirname (cfg ),"settings.json")
        prov =model_rows (base ,names ,ctx ,shown ,reasoning =getattr (a ,"thinks",False ))
        if not a .write :
            _mc.say (block (f"Pi, {cfg }:",{"providers":{"moe-cache":prov }}))
            _mc.say (block (f"Pi, {settings } (default model):",{"defaultProvider":"moe-cache","defaultModel":name }))
            _mc.say ("apply with: moe_cache.py connect pi --write  (merges into both files; then run: pi)")
            return 0 
        data ,sdata =load_json_object (cfg ,"pi","Pi models.json"),load_json_object (settings ,"pi","Pi settings")
        want_dict (data ,["providers"],cfg ,"pi")["moe-cache"]=prov 
        sdata ["defaultProvider"],sdata ["defaultModel"]="moe-cache",name 
        # both files or neither: written to temporary files first, then moved into place; when the second move fails the first file is put back
        pair =[(f ,dd ,file_eol (f ),os .path .isfile (f ))for f ,dd in ((cfg ,data ),(settings ,sdata ))]
        for f ,dd ,eol ,existed in pair :
            keep_first_backup (f )
        olds ={os .path .realpath (f ):(open (f ,"rb").read ()if existed else None )for f ,dd ,eol ,existed in pair }
        staged =[]
        try :
            for f ,dd ,eol ,existed in pair :
                f =os .path .realpath (f )
                os .makedirs (os .path .dirname (f )or ".",exist_ok =True )
                staged .append ((f ,stage_private (f ,json_text (dd ),eol )))
            moved =[]
            try :
                for f ,tmp in staged :
                    os .replace (tmp ,f )
                    moved .append (f )
            except OSError :
                for f in moved :# put the first file back as it was
                    o =olds .get (f )
                    try :
                        if o is None :
                            os .unlink (f )
                        else :
                            with open (f ,"wb")as fh :
                                fh .write (o )
                    except OSError :
                        pass 
                raise 
        finally :
            for f ,tmp in staged :
                if os .path .lexists (tmp ):
                    try :
                        os .unlink (tmp )
                    except OSError :
                        pass 
        _mc.say ("Pi now "+done ("",cfg ,f"; default model in {settings }; run: pi").lstrip ())
        return 0 
    if a .agent =="openclaw":
        cfg =a .config or os .path .join (home ,".openclaw","openclaw.json")
        prov =model_rows (base ,names ,ctx ,shown ,reasoning =getattr (a ,"thinks",False ))
        if not a .write :
            _mc.say (block (f"OpenClaw, {cfg } (JSON5 file; plain JSON is written):",{"models":{"providers":{"moe-cache":prov }},
            "agents":{"defaults":{"model":{"primary":f"moe-cache/{name }"}}}}))
            _mc.say ("apply with: moe_cache.py connect openclaw --write  (merges into that file; a file with comments or JSON5 syntax is refused, not rewritten)")
            return 0 
        data =load_json_object (cfg ,"openclaw","OpenClaw config")
        want_dict (data ,["models","providers"],cfg ,"openclaw")["moe-cache"]=prov 
        dflt =want_dict (data ,["agents","defaults"],cfg ,"openclaw")
        if isinstance (dflt .get ("model"),dict ):
            dflt ["model"]["primary"]=f"moe-cache/{name }"
        elif dflt .get ("model")is None or isinstance (dflt .get ("model"),str ):# the docs allow a plain string for the primary model
            dflt ["model"]={"primary":f"moe-cache/{name }"}
        else :
            _mc.say (f"moe-cache: warning: agents.defaults.model in {cfg } is not an object, so it is left alone: choose moe-cache/{name } in OpenClaw",err =True )
        eol =file_eol (cfg )
        keep_first_backup (cfg )
        write_private (cfg ,json_text (data ),eol )
        _mc.say ("OpenClaw now "+done ("",cfg ,f"; restart its gateway, then use model moe-cache/{name }").lstrip ())
        return 0 
    if a .agent =="qwen":
        cfg =a .config or os .path .join (home ,".qwen","settings.json")
        ents =qwen_entries (base ,names ,ctx )
        if not a .write :
            _mc.say (block (f"Qwen Code, {cfg }:",{"env":{QWEN_KEY_VAR :shown or "none"},"modelProviders":{"openai":ents },
            "security":{"auth":{"selectedType":"openai"}},"model":{"name":name }}))
            _mc.say ("apply with: moe_cache.py connect qwen --write  (merges into that file; then run: qwen)")
            return 0 
        data =load_json_object (cfg ,"qwen","Qwen Code settings")
        want_dict (data ,["env"],cfg ,"qwen")[QWEN_KEY_VAR ]=key or "none"
        mp =want_dict (data ,["modelProviders"],cfg ,"qwen")
        cur =mp .setdefault ("openai",[])
        if not isinstance (cur ,list ):
            raise SystemExit (f"{cfg }: modelProviders.openai is not a list: nothing written; add the settings printed by 'moe_cache.py connect qwen' by hand")
        mp ["openai"]=[e for e in cur if not (isinstance (e ,dict )and e .get ("envKey")==QWEN_KEY_VAR )]+ents # ours replaced, the user's own kept
        want_dict (data ,["security","auth"],cfg ,"qwen")["selectedType"]="openai"
        want_dict (data ,["model"],cfg ,"qwen")["name"]=name 
        eol =file_eol (cfg )
        keep_first_backup (cfg )
        write_private (cfg ,json_text (data ),eol )
        _mc.say ("Qwen Code now "+done ("",cfg ,"; run: qwen").lstrip ())
        return 0 
        # aider: its YAML cannot be merged without a YAML library, so it gets a file of its own (and a model-metadata file for the window)
    cfg =a .config or os .path .join (home ,".aider.moe-cache.conf.yml")
    meta =os .path .join (os .path .dirname (os .path .abspath (cfg )),".aider.moe-cache.model.metadata.json")
    entries ={f"openai/{n }":{"max_tokens":agent_output (ctx ),"max_input_tokens":win ,"max_output_tokens":agent_output (ctx ),
    "input_cost_per_token":0 ,"output_cost_per_token":0 ,"litellm_provider":"openai","mode":"chat"}for n in names }
    yml ="\n".join ([AIDER_MARK ,f"openai-api-base: {q (base )}",f"openai-api-key: {q (shown or 'none')}",
    f"model: {q ('openai/'+name )}",f"model-metadata-file: {q (meta )}"])+"\n"
    if not a .write :
        _mc.say (f"  Aider, {cfg }:\n"+"\n".join ("    "+l for l in yml .splitlines ())+"\n"+block (f"and {meta }:",entries ))
        _mc.say (f"apply with: moe_cache.py connect aider --write  (writes those two files of its own, your .aider.conf.yml is not touched; then run: aider --config {cfg })")
        return 0 
    old_meta =load_json_object (meta ,"aider","Aider model metadata")
    old_meta .update (entries )
    meta_eol =file_eol (meta )
    keep_first_backup (cfg )
    keep_first_backup (meta )
    write_private (cfg ,yml ,file_eol (cfg ))
    write_private (meta ,json_text (old_meta ),meta_eol )
    _mc.say (f"Aider settings for {name } at {base } (context {win } of the server's {ctx }) written to {cfg } and {meta }; run: aider --config {cfg }")
    return 0 


def _prune (data ,path ):
    """Delete the nested key data[path[0]]...[path[-1]] and drop parent dicts left empty on the way. True when something was deleted."""
    chain ,cur =[],data 
    for k in path :
        if not isinstance (cur ,dict )or k not in cur :
            return False 
        chain .append ((cur ,k ))
        cur =cur [k ]
    del chain [-1 ][0 ][chain [-1 ][1 ]]
    for parent ,k in reversed (chain [:-1 ]):
        child =parent [k ]
        if isinstance (child ,dict )and not child :
            del parent [k ]
        else :
            break 
    return True 


def free_name (path ):
    """path, or path.1, path.2 ... when that exists: an earlier .removed copy is never overwritten."""
    p ,i =path ,0 
    while os .path .lexists (p ):
        i +=1 
        p =f"{path }.{i }"
    return p 


def bak_json (path ):
    """The JSON object in the first backup beside path ({} when there is none or it is not a plain JSON object)."""
    try :
        d =json .load (open (path +".bak",encoding ="utf-8"))
        return d if isinstance (d ,dict )else {}
    except (OSError ,ValueError ):
        return {}
