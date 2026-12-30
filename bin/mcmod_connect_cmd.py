# mcmod_connect_cmd: part of bin/moe_cache_connect.py (connect, remove, check, apply and agent snippets; CLEANUP-1709 P1), run into its globals
def connect_remove (a ):
    """connect AGENT --remove: disconnect the agent by taking out ONLY what connect wrote (everything else the user has in the file stays; unlike
    --undo the whole .bak is not copied back). No server needed. Every file that changed is kept first as <file>.removed."""
    if a .agent =="hermes":
        raise SystemExit ("njae: Hermes: copy config.yaml.bak (kept beside Hermes' config.yaml by connect) back over config.yaml; `hermes config path` shows where it is")
    paths =agent_config_paths (a .agent ,a .config )
    n =0 

    def keep_copy (real ):
        """Copy the file as it is to <file>.removed; Claude Code's project file holds the key, so its copy goes to the cache folder (like its .bak)."""
        dst =free_name (claude_backup_path (real )[:-4 ]+".removed"if a .agent =="claude"else real +".removed")
        os .makedirs (os .path .dirname (dst ),exist_ok =True )
        shutil .copy2 (real ,dst )
        return dst 

    def saved (real ,data ,extra =""):
        dst =keep_copy (real )
        write_private (real ,json_text (data ),file_eol (real ))
        _mc.say (f"njae: {a .agent }: removed njae from {real }; the file as it was is kept as {dst }"+extra )
        return 1 

    for cfg in paths :
        real =os .path .realpath (cfg )
        if not os .path .isfile (real ):
            continue 
        changed =False 
        if a .agent =="codex":
            try :
                raw =open (real ,"rb").read ().decode ("utf-8")
            except UnicodeDecodeError :
                raise SystemExit (f"{real } is not UTF-8 text: nothing removed; delete the '# >>> moe-cache' blocks by hand")
            out ,skipping =[],False 
            for ln in raw .replace ("\r\n","\n").splitlines ():
                if ln .startswith ("# >>> moe-cache"):
                    skipping =True 
                elif skipping and ln .startswith ("# <<< moe-cache"):
                    skipping =False 
                elif not skipping :
                    if ln .startswith ("#moe-cache-off# "):
                        ln =ln [len ("#moe-cache-off# "):]
                    out .append (ln )
            if skipping :
                raise SystemExit (f"{real } has a njae block without its end line: nothing removed; fix or remove it")
            if out !=raw .replace ("\r\n","\n").splitlines ():
                body ="\n".join (out ).strip ("\n")# the blank lines connect put around its blocks go with them
                try :
                    import tomllib 
                    tomllib .loads (body +"\n")
                except ImportError :
                    pass 
                except ValueError as e :# e.g. the user added the same top-level key after connect: the restored line would be a duplicate
                    raise SystemExit (f"{real }: removing the blocks would leave invalid TOML ({e }): nothing changed; remove the '# >>> moe-cache' blocks by hand")
                dst =keep_copy (real )
                write_private (real ,body +"\n"if body else "",file_eol (real ))
                _mc.say (f"njae: codex: removed njae from {real }; the file as it was is kept as {dst }")
                n +=1 
        elif a .agent =="aider":
            if cfg ==paths [0 ]:
                if open (real ,encoding ="utf-8",errors ="replace").readline ().rstrip ("\r\n")==AIDER_MARK :
                    dst =free_name (real +".removed")
                    os .replace (real ,dst )
                    _mc.say (f"njae: aider: removed njae from {real }; the file as it was is kept as {dst }")
                    n +=1 
                continue 
            data =load_json_object (real ,"aider","Aider model metadata")
            dead =[k for k ,v in data .items ()if k .startswith ("openai/")and isinstance (v ,dict )
            and v .get ("litellm_provider")=="openai"and v .get ("input_cost_per_token")==0 and v .get ("output_cost_per_token")==0 ]
            for k in dead :
                del data [k ]
            if dead :
                if data :
                    n +=saved (real ,data )
                else :
                    dst =free_name (real +".removed")
                    os .replace (real ,dst )
                    _mc.say (f"njae: aider: removed njae from {real }; the file as it was is kept as {dst }")
                    n +=1 
            continue 
        else :
            data =load_json_object (real ,a .agent ,"config")
            if a .agent =="opencode":
                if _prune (data ,["provider","moe-cache"]):
                    changed =True 
                if isinstance (data .get ("model"),str )and data ["model"].startswith ("moe-cache/"):
                    old =bak_json (real ).get ("model")
                    if isinstance (old ,str )and not old .startswith ("moe-cache/"):
                        data ["model"]=old 
                    else :
                        data .pop ("model",None )
                    changed =True 
            elif a .agent =="claude":
                env =data .get ("env")
                # ours = the signature claude_env writes (attribution header "0", the small model equal to the model); a user's own ANTHROPIC_BASE_URL is not touched
                if isinstance (env ,dict )and "ANTHROPIC_BASE_URL"in env and env .get ("CLAUDE_CODE_ATTRIBUTION_HEADER")=="0"and env .get ("ANTHROPIC_MODEL")and env .get ("ANTHROPIC_MODEL")==env .get ("ANTHROPIC_SMALL_FAST_MODEL"):
                    try :
                        old =json .load (open (claude_backup_path (real ),encoding ="utf-8")).get ("env",{})
                    except (OSError ,ValueError ,AttributeError ):
                        old ={}
                    for k in ("ANTHROPIC_BASE_URL","ANTHROPIC_AUTH_TOKEN","ANTHROPIC_MODEL","CLAUDE_CODE_ATTRIBUTION_HEADER","ANTHROPIC_SMALL_FAST_MODEL"):
                        env .pop (k ,None )
                        if isinstance (old ,dict )and k in old :# what the user had before the first connect comes back
                            env [k ]=old [k ]
                    if not env :
                        _prune (data ,["env"])
                    changed =True 
            elif a .agent =="pi"and cfg ==paths [0 ]:
                changed =_prune (data ,["providers","moe-cache"])
            elif a .agent =="pi":
                if data .get ("defaultProvider")=="moe-cache":
                    old =bak_json (real )
                    for k in ("defaultProvider","defaultModel"):
                        data .pop (k ,None )
                        if k in old :# the user's earlier default comes back
                            data [k ]=old [k ]
                    changed =True 
            elif a .agent =="openclaw":
                if _prune (data ,["models","providers","moe-cache"]):
                    changed =True 
                ag =data .get ("agents")
                dfl =ag .get ("defaults")if isinstance (ag ,dict )else None 
                m =dfl .get ("model")if isinstance (dfl ,dict )else None 
                ours =(m .get ("primary")if isinstance (m ,dict )else m )
                if isinstance (ours ,str )and ours .startswith ("moe-cache/"):
                    ob =bak_json (real ).get ("agents",{})
                    ob =ob .get ("defaults",{}).get ("model")if isinstance (ob ,dict )and isinstance (ob .get ("defaults"),dict )else None 
                    oprim =ob .get ("primary")if isinstance (ob ,dict )else ob 
                    if isinstance (m ,dict ):
                        _prune (data ,["agents","defaults","model","primary"])
                    else :
                        _prune (data ,["agents","defaults","model"])
                    if ob is not None and not (isinstance (oprim ,str )and oprim .startswith ("moe-cache/")):
                        want_dict (data ,["agents","defaults"],real ,"openclaw")["model"]=ob # the user's earlier model setting, in the shape they had
                    changed =True 
            elif a .agent =="qwen":
                mp =data .get ("modelProviders")if isinstance (data .get ("modelProviders"),dict )else {}
                cur =mp .get ("openai")if isinstance (mp .get ("openai"),list )else []
                keep =[e for e in cur if not (isinstance (e ,dict )and e .get ("envKey")==QWEN_KEY_VAR )]
                ids =[e .get ("id")for e in cur if isinstance (e ,dict )and e .get ("envKey")==QWEN_KEY_VAR ]
                if len (keep )!=len (cur ):
                    if keep :
                        mp ["openai"]=keep 
                    else :
                        _prune (data ,["modelProviders","openai"])
                    changed =True 
                if isinstance (data .get ("env"),dict )and QWEN_KEY_VAR in data ["env"]:
                    _prune (data ,["env",QWEN_KEY_VAR ])
                    changed =True 
                ob =bak_json (real )
                if isinstance (data .get ("model"),dict )and data ["model"].get ("name")in ids :
                    _prune (data ,["model","name"])
                    oname =ob .get ("model",{}).get ("name")if isinstance (ob .get ("model"),dict )else None 
                    if isinstance (oname ,str ):
                        want_dict (data ,["model"],real ,"qwen")["name"]=oname 
                    changed =True 
                left =mp .get ("openai")
                if not (isinstance (left ,list )and left ):
                    sec =data .get ("security")
                    auth =sec .get ("auth")if isinstance (sec ,dict )else None 
                    if isinstance (auth ,dict )and auth .get ("selectedType")=="openai":
                        _prune (data ,["security","auth","selectedType"])
                        osel =ob .get ("security",{}).get ("auth",{}).get ("selectedType")if isinstance (ob .get ("security"),dict )and isinstance (ob ["security"].get ("auth"),dict )else None 
                        if isinstance (osel ,str ):
                            want_dict (data ,["security","auth"],real ,"qwen")["selectedType"]=osel # e.g. qwen-oauth
                        changed =True 
            if changed and data =={}and a .agent =="claude":
                dst =keep_copy (real )
                os .unlink (real )
                _mc.say (f"njae: claude: removed njae from {real }; the file as it was is kept as {dst } (now empty: the file is deleted)")
                n +=1 
            elif changed :
                n +=saved (real ,data )
    if not n :
        _mc.say (f"njae: {a .agent }: nothing to remove: no njae entry in {', '.join (paths )}",err =True )
        return 1 
    return 0 


def connect (argv ):
    ap =argparse .ArgumentParser (prog ="njae connect",description ="point a coding agent at a running njae server (started with --agent). "
    "Prints the config; --write applies it (Hermes through 'hermes config set'; OpenCode, Codex CLI, Pi, OpenClaw and Qwen Code by merging their config file, old file kept as .bak; "
    "aider = its own two files, run it with --config; "
    "claude = Claude Code through llama-server's Anthropic-compatible /v1/messages: prints the ANTHROPIC_* lines, --write merges them into this folder's .claude/settings.local.json)")
    ap .add_argument ("agent",choices =["hermes","opencode","claude","codex","pi","openclaw","aider","qwen"])
    ap .add_argument ("--url",help ="the server (default: the on-demand endpoint's port when `on-demand` has a model, else http://127.0.0.1:8080)")
    ap .add_argument ("--api-key",default =None ,help ="the server's API key (default: LLAMA_API_KEY for a server on this machine, else the stored key when the server asks for one)")
    ap .add_argument ("--write",action ="store_true")
    ap .add_argument ("--go",action ="store_true",help ="the one-click form: --write, then --check (config merged, then the end-to-end check; exit 0/1)")
    ap .add_argument ("--undo",action ="store_true",help ="put the agent's config back as it was before the first connect (the .bak copy; the file as it is now is kept as .undone); no server needed")
    ap .add_argument ("--remove",action ="store_true",help ="disconnect the agent: take out only the njae entries connect wrote (and put the user's own default model back where it was recorded); "
    "everything else in the config stays, the file as it was is kept as .removed; no server needed")
    ap .add_argument ("--config",help ="file to merge into (opencode: ~/.config/opencode/opencode.json; claude: ./.claude/settings.local.json of this folder; codex: ~/.codex/config.toml; pi: ~/.pi/agent/models.json; openclaw: ~/.openclaw/openclaw.json; qwen: ~/.qwen/settings.json; aider: ~/.aider.moe-cache.conf.yml)")
    ap .add_argument ("--check",action ="store_true",help ="prove the agent's setup works end to end (config, /v1/models, a streamed chat, a tool-call round trip, the window); "
    "with --write, after writing; exit 0/1")
    ap .add_argument ("--json",action ="store_true",help ="with --check: the result as JSON")
    ap .add_argument ("--timeout",type =float ,default =180 ,help ="with --check: seconds to wait for each model reply (default 180)")
    a =ap .parse_args (argv )
    if a .go :
        if a .undo or a .remove :
            ap .error ("--go does not go with --undo or --remove")
        a .write =a .check =True
    if a .json and not a .check :
        ap .error ("--json goes with --check")
    a .url_given =a .url 
    if a .undo :
        if a .write or a .check :
            ap .error ("--undo does not go with --write or --check")
        return connect_undo (a )
    if a .remove :
        if a .write or a .check or a .undo :
            ap .error ("--remove does not go with --write, --check or --undo")
        return connect_remove (a )
    if a .check and not a .write :
        return connect_check (a )
    try :
        rc =connect_apply (a )
    except OSError as e :# a read-only folder, a file the agent holds open (Windows), a directory where a file should be, no permission
        raise SystemExit (f"njae: cannot {'write'if a .write else 'read'} {e .filename2 or e .filename or 'the agent config'}: {e .strerror or e } - {a .agent } was not connected")
    return connect_check (a )if a .check and not rc else rc 


def ambient_key (url ):
    """LLAMA_API_KEY from the environment, for a server on this machine only: a --url that names another host never gets a key the user did not type for it."""
    return os .environ .get ("LLAMA_API_KEY")if _mc.loopback_url (url )else None 


def connect_check (a ):
    """connect NAME --check: bin/moe_cache_check.py runs the five steps against the server the agent's config points to (or the one connect would use)."""
    from moe_cache_check import check_agent 
    return check_agent (a .agent ,a .url_given ,a .config ,a .json ,a .timeout ,_mc.default_agent_url (),lambda url :_mc.key_for (url ,a .api_key or ambient_key (url )or None ,_mc.launcher_owns (url )),agent_window )


def connect_apply (a ):
    a .url =a .url or _mc.default_agent_url ()
    a .api_key =_mc.key_for (a .url ,a .api_key or ambient_key (a .url ),_mc.launcher_owns (a .url ))
    name ,ctx =_mc.server_info (a .url ,a .api_key )
    if not name :
        st =_mc.http (a .url .rstrip ("/")+"/v1/models",api_key =a .api_key ,timeout =3 )[0 ]
        if st in (401 ,403 ):# the server is there but refuses our key (e.g. HOME points at a folder without the stored key)
            raise SystemExit (f"the server at {a .url } answers {st }: it wants its API key. Give it with --api-key KEY (or LLAMA_API_KEY), "
            "or run connect as the user who started the server: the stored key is `njae key`")
        from moe_cache_pick import picked 
        p =picked ()
        raise SystemExit (f"no llama-server answers at {a .url } (start one with: njae-server MODEL.gguf --agent"
        +(f"; or `njae server --agent` / `on-demand` for your picked model, {os .path .basename (p [0 ])}"if p else 
        "; `njae pick` recommends a model for this machine")+")")
    ctx =ctx or 65536 
    thinks =_mc.server_thinks (a .url ,a .api_key )# LAUNCHER-1464 (trap 15): "reasoning" in the configs follows the model's template
    a .thinks =bool (thinks )
    if thinks is None :# critic finding 5: said, not silent
        _mc.say ("njae: could not read the server's chat template (/props): the agent configs say \"reasoning\": false; set it to true there if the model thinks")
    _mc.say (agent_limits_line (ctx ))
    base =a .url .rstrip ("/")+"/v1"
    if a .agent in ("codex","pi","openclaw","aider","qwen"):
        return connect_extra (a ,name ,ctx ,base ,[name ]+[n for n in _mc.server_models (a .url ,a .api_key )if n !=name ])# on-demand with several models: all of them
    if a .agent =="hermes":
        if ctx <64000 :
            _mc.say (f"njae: warning: the server's context is {ctx }; Hermes Agent refuses less than 64000 (restart with --agent or --ctx 65536)",err =True )
            # AGENTS-036: the key goes into Hermes' .env (0600) and config.yaml names it as ${MOE_CACHE_API_KEY}; `hermes config set` would put the key
            # itself on its command line, readable by other users of the machine in the process list
        sets =[("model.provider","custom"),("model.base_url",base ),("model.default",name ),("model.context_length",str (ctx )),
        ("model.api_key","${"+HERMES_KEY_ENV +"}"if a .api_key else "none")]
        if not a .write :
            _mc.say (agent_snippets (None ,name ,ctx ,a .api_key ,base =base ,only ="hermes",hide_key =True ))
            _mc.say ("apply with: "+" && ".join (f"hermes config set {k } {v }"for k ,v in sets )
            +"   (or: njae connect hermes --write)")
            if a .api_key :
                _mc.say (f"and put the key in Hermes' .env as {HERMES_KEY_ENV }={KEY_HINT } (--write does this, mode 0600)")
            return 0 
        h =shutil .which ("hermes")
        if not h :
            raise SystemExit ("hermes is not on PATH (install: https://github.com/NousResearch/hermes-agent)")
        if a .api_key :
            env_file =hermes_env_file (h )
            if not env_file :
                raise SystemExit ("`hermes config path` did not answer, so the launcher cannot tell where Hermes keeps its .env for the API key; nothing was changed. "
                "Type the key in Hermes instead: Settings -> Model.")
            put_env_line (env_file ,HERMES_KEY_ENV ,a .api_key )
        bak ,prev =hermes_backup (h )
        done_keys =[]
        for k ,v in sets :
            try :
                r =_mc.subprocess .run ([h ,"config","set",k ,v ],capture_output =True ,text =True ,encoding ="utf-8",errors ="replace",timeout =60 )
                bad =(r .stderr or r .stdout ).strip ()[-300 :]if r .returncode else ""
            except (OSError ,_mc.subprocess .SubprocessError )as e :
                r ,bad =None ,f"{type (e ).__name__ }: {e }"
            if r is None or r .returncode :
                what =("; the old config is kept as "+bak +" (copy it back over config.yaml to undo)")if bak else ""
                raise SystemExit (f"hermes config set {k } failed: {bad }\n  Hermes is only partly set up now: done {', '.join (done_keys )or 'nothing'}, not done "
                f"{', '.join (x for x ,_ in sets if x not in done_keys )}{what }. Run the command again, or finish by hand with the lines it prints without --write.")
            done_keys .append (k )
        hermes_connected (h ,base )
        _mc.say (f"Hermes Agent now uses {name } at {base } (context {ctx }); run: hermes")
        if prev :
            _mc.say (f"  before: {prev }; old config kept as {bak } (copy it back over config.yaml to undo)")
        if a .api_key :
            _mc.say (f"  the API key is in Hermes' .env as {HERMES_KEY_ENV } (mode 0600); config.yaml holds only ${{{HERMES_KEY_ENV }}}. It was never on a command line.")
        return 0 
    if a .agent =="claude":
        env =claude_env (a .url ,name ,a .api_key )
        if not a .write :
            _mc.say (claude_snippets (env ,ctx ,hide_key =bool (a .api_key )))
            _mc.say ("apply to this folder only with: njae connect claude --write  (merges into ./.claude/settings.local.json; nothing is written without --write)")
            return 0 
        cfg =a .config or os .path .join (os .getcwd (),".claude","settings.local.json")
        bak =write_claude_settings (cfg ,env )
        _mc.say (f"Claude Code in {os .path .dirname (os .path .dirname (cfg ))or '.'} now uses {name } at {a .url } (context {ctx }); config {os .path .realpath (cfg )}"
        +(f" (old file kept as {bak }, outside the project)"if bak else "")+"; run: claude")
        if not a .config and gitignore_settings_local (os .getcwd ()):
            _mc.say ("njae: added .claude/settings.local.json to .gitignore (the file holds the API key)")
        hint =None if a .config else project_folder_hint (os .getcwd ())
        if hint :
            _mc.say ("njae: warning: "+hint ,err =True )
        if ctx <64000 :
            _mc.say (f"njae: warning: the server's context is {ctx }; Claude Code sends a long system prompt (restart with --agent or --ctx 65536)",err =True )
        return 0 
    cfg =a .config or os .path .join (os .environ .get ("XDG_CONFIG_HOME")or os .path .join (os .path .expanduser ("~"),".config"),"opencode","opencode.json")
    warn =[]
    if not a .config :
        cfg ,warn =opencode_config_target (cfg )
    names =[name ]+[n for n in _mc.server_models (a .url ,a .api_key )if n !=name ]# on-demand with several models (N9): all of them
    entry ={"npm":"@ai-sdk/openai-compatible","name":"moe-cache","options":dict ({"baseURL":base },**({"apiKey":a .api_key }if a .api_key else {}),
    **({"headerTimeout":opencode_header_timeout (ctx )}if opencode_header_timeout (ctx )else {})),
    "models":{n :{"name":n ,"tool_call":True ,"limit":{"context":ctx ,"output":min (32768 ,max (4096 ,ctx //4 ))}}for n in names }}
    if not a .write :
        _mc.say (agent_snippets (None ,name ,ctx ,a .api_key ,base =base ,only ="opencode",hide_key =True ))
        _mc.say (f"apply with: njae connect opencode --write  (merges into {cfg })")
        return 0 
    data ={"$schema":"https://opencode.ai/config.json"}
    eol ="\n"
    if os .path .isfile (cfg ):
        eol =file_eol (cfg )
        try :
            data =json .load (open (cfg ,encoding ="utf-8-sig"))
        except ValueError :
            raise SystemExit (f"{cfg } is not plain JSON (comments?): add the block printed by 'njae connect opencode' by hand")
        if not isinstance (data ,dict )or not isinstance (data .get ("provider",{}),dict ):
            raise SystemExit (f"{cfg } is not an OpenCode config object (a JSON object with a 'provider' object): add the block printed by 'njae connect opencode' by hand")
        keep_first_backup (cfg )# the first backup is the user's own setup: a second connect, with or without our provider in the file, never replaces it
    data .setdefault ("provider",{})["moe-cache"]=entry 
    data ["model"]=f"moe-cache/{name }"
    write_private (cfg ,json_text (data ),eol )# the file holds the API key: private to this user, through a temporary file, a symlinked config stays a link
    _mc.say (f"OpenCode now uses moe-cache/{name } at {base } (context {ctx }); config {os .path .realpath (cfg )}"+(" (old file: .bak)"if os .path .isfile (bak_path (cfg ))else ""))
    for w in warn :
        _mc.say ("njae: warning: "+w ,err =True )
    return 0 



def agent_snippets (port ,model ,ctx ,api_key ,host ="",base =None ,only =None ,hide_key =False ):
    """What an agent needs to use this server: the OpenAI-compatible base URL, the model name and the context, as config blocks for Hermes Agent
    (~/.hermes/config.yaml) and OpenCode (opencode.json)."""
    if base is None :
        h ="127.0.0.1"if host in ("","0.0.0.0","::")else host 
        base =f"http://{h }:{port }/v1"
    if api_key and hide_key :# the launcher's own printout goes to terminals and logs: point at the key instead of showing it
        api_key ="<your API key: python3 bin/moe_cache.py key>"
    key =api_key or "none"
    out =min (32768 ,max (4096 ,ctx //4 ))# room left for the answer
    head =["njae: agent mode ready. OpenAI-compatible endpoint:",
    f"  base URL {base }   model {model }   context {ctx }   API key {'(set)'if api_key else 'none'}"]
    hermes =[
    "  Hermes Agent, ~/.hermes/config.yaml:",
    "    model:",
    "      provider: custom",
    f"      base_url: {base }",
    f"      default: {model }",
    f"      context_length: {ctx }",
    f"      api_key: {key }"]
    opencode =[
    "  OpenCode, opencode.json:",
    '    {"$schema": "https://opencode.ai/config.json", "provider": {"moe-cache": {"npm": "@ai-sdk/openai-compatible", "name": "moe-cache",',
    f'      "options": {{"baseURL": "{base }"'+(f', "apiKey": "{api_key }"'if api_key else "")+
    (f', "headerTimeout": {opencode_header_timeout (ctx )}'if opencode_header_timeout (ctx )else "")+'},',
    f'      "models": {{"{model }": {{"name": "{model }", "tool_call": true, "limit": {{"context": {ctx }, "output": {out }}}}}}}}}}},',
    f'     "model": "moe-cache/{model }"}}']
    if only =="hermes":
        return "\n".join (hermes )
    if only =="opencode":
        return "\n".join (opencode )
    return "\n".join (head +hermes +opencode +["  or let the launcher write them: njae connect hermes|opencode --write"+(f" --url http://127.0.0.1:{port }"if port and port !=8080 else "")])
