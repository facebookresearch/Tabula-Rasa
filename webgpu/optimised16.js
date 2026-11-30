// Specialised renderer for the Full HD demo. The comparison compiles the same shader.
class Optimised16Renderer extends WebGPUNoiseRenderer {
    static async createPass(renderer) {
        if (!renderer.device.features.has('subgroups')) return null;
        const code = await renderer.loadShader('shaders/noise16_pack16.wgsl');
        const module = renderer.device.createShaderModule({ label: 'optimised16', code });
        const pipeline = await renderer.device.createComputePipelineAsync({
            label: 'optimised16', layout: renderer.computePipelineLayout,
            compute: { module, entryPoint: 'main' },
        });
        return { pipeline, pixelsPerGroup: 16 };
    }

    async init() {
        this.resolutionX = this.canvas.width = 1920;
        this.resolutionY = this.canvas.height = 1080;
        this.setSampleCount(16);
        this.setHistogramBinCount(64);
        this.setFieldType(1);
        this.rngType = 1;
        this.estimatorMode = 0;
        this.frameGeneration = 0;
        await super.init({ requestSubgroups: true });
        this.fallbackReason = '16-lane subgroups unavailable';
        try {
            this.noisePass = await Optimised16Renderer.createPass(this);
        } catch (error) {
            this.fallbackReason = 'optimised16 failed to compile';
            console.warn(this.fallbackReason, error);
        }
        this.configureControls();
    }

    configureControls() {
        document.title = 'optimised16 | Tabula Rasa';
        document.querySelector('.page-head h1').textContent = 'Tabula Rasa: optimised16';
        const link = document.getElementById('demoSwitch');
        link.href = 'index.html';
        link.textContent = 'Default demo';
        this.kernelStatus = document.getElementById('kernelStatus');
        this.kernelStatus.hidden = false;
        document.getElementById('showHistogram').checked = false;
        for (const [id, value] of Object.entries({
            resWidth: this.resolutionX, resHeight: this.resolutionY,
            sample: this.sampleCount, binCount: this.histogramBinCount,
        })) {
            const slider = document.getElementById(id + 'Slider');
            slider.max = Math.max(Number(slider.max), value);
            slider.step = 1;
            slider.value = value;
            document.getElementById(id + 'Value').textContent = value;
        }
    }

    getOptimised16Pass() {
        return this.sampleCount === 16 && this.histogramBinCount === 64 && this.fieldType === 1 &&
            this.rngType === 1 && this.estimatorMode === 0 && this.outputMode === 0 ? this.noisePass : null;
    }

    render(skipScreenOutput = false) {
        const pass = this.getOptimised16Pass();
        const label = pass ? 'Active kernel: optimised16' :
            'Active kernel: reference (' + (this.noisePass ? 'non-preset settings' : this.fallbackReason) + ')';
        if (this.kernelStatus.textContent !== label) this.kernelStatus.textContent = label;
        super.render(skipScreenOutput, pass);
    }

    nextFrame(animate, stop) {
        const generation = ++this.frameGeneration;
        if (document.hidden || this.isExporting) return requestAnimationFrame(animate);
        // Wait for one GPU frame, not a display refresh. Ignore completions from before a restart.
        this.device.queue.onSubmittedWorkDone().then(() => {
            if (generation === this.frameGeneration) animate();
        }).catch(error => {
            if (generation === this.frameGeneration) stop();
            console.warn('GPU playback interrupted:', error);
        });
        return null;
    }
}
