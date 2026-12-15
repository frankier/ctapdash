from selenium import webdriver


def test_copy():
    with webdriver.Safari() as safari:
        safari.get("about:blank")
        print(
            "Experiment standalone",
            safari.execute_script("""
        const src = document.createElement('canvas'), dst = document.createElement('canvas')
        src.width = dst.width = 958
        src.height = dst.height = 584
        document.body.appendChild(dst)
        const gl = src.getContext('webgl', {antialias:false,depth:false})
        const ctx = dst.getContext('2d')
        const trace = []
        for (let i=0;i<5;i++){
            gl.clearColor(i/5,0,0,1)
            gl.clear(gl.COLOR_BUFFER_BIT)
            gl.finish()
            if(gl.isContextLost()) {trace.push("lost");break}
            const t=performance.now()
            ctx.drawImage(src,0,0,958,584,0,0,958,584)
            const t2=performance.now()
            gl.finish()
            trace.push([t2-t,performance.now()-t2,gl.isContextLost()])
        }
        return trace
        """),
            flush=True,
        )
