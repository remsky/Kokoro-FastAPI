// endpoints are built from the server's root path, so a UVICORN_ROOT_PATH mount still resolves

class Config {
    constructor() {
        this.rootPath = '';
        this.version = '';
        this.tuner = false;
        this.voiceSaving = false;
        this.initialized = false;
        this.initPromise = this.initialize();
    }
    
    async initialize() {
        try {
            this.detectRootPath();

            const configUrl = `${this.rootPath}/web/config`;
            const response = await fetch(configUrl);
            if (response.ok) {
                const serverConfig = await response.json();
                if (serverConfig.root_path !== undefined) {
                    this.rootPath = serverConfig.root_path.replace(/\/$/, '');
                    console.log('Config loaded from server. Root path:', this.rootPath);
                }
                if (serverConfig.version !== undefined) {
                    this.version = serverConfig.version;
                }
                this.tuner = serverConfig.tuner === true;
                this.voiceSaving = serverConfig.voice_saving === true;
            } else {
                console.log('Using detected root path:', this.rootPath);
            }
        } catch (error) {
            console.log('Using detected root path (fetch failed):', this.rootPath, error.message);
        }
        this.initialized = true;
    }
    
    detectRootPath() {
        // the last /web segment is the player's own, the root can start with /web too (/webui)
        const match = window.location.pathname.match(/^(.*)\/web(?:\/|$)/);
        this.rootPath = (match ? match[1] : '').replace(/\/$/, '');
        console.log('Config initialized with detected rootPath:', this.rootPath);
    }
    
    async ensureInitialized() {
        if (!this.initialized) {
            await this.initPromise;
        }
    }
    
    async getApiUrl(endpoint) {
        await this.ensureInitialized();

        if (!endpoint.startsWith('/')) {
            endpoint = '/' + endpoint;
        }

        return `${this.rootPath}${endpoint}`;
    }
}

export const config = new Config();
export default config;
