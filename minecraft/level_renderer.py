import os
import subprocess
import wandb

def make_render_script(scriptpath, scriptname, obj_path, obj_name, worldname, coords):
    # Ensure paths use forward slashes for Mineways compatibility
    s_path = scriptpath.replace('\\', '/')
    o_path = obj_path.replace('\\', '/')
    
    script_file = os.path.join(scriptpath, scriptname) + '.mwscript'
    
    with open(script_file, 'w') as f:
        f.write('Save Log file: ' + s_path + '/' + scriptname + '.log\n')
        f.write('Set render type: Wavefront OBJ absolute indices\n')
        f.write('Minecraft world: ' + worldname + '\n')
        f.write('Selection location min to max: {}, {}, {} to {}, {}, {}\n'.format(
            coords[0][0], coords[1][0], coords[2][0],
            coords[0][1] - 1, coords[1][1] - 1, coords[2][1] - 1
        ))
        f.write("Scale model by making each block 100 cm high\n")
        f.write('Export for Rendering: ' + o_path + '/' + obj_name + '.obj\n')

def make_obj(scriptpath, scriptnames, worldpath=r"C:\Users\aidan\source\repos\World-GAN\input\minecraft"):
    # Normalize worldpath to handle Windows/Linux slashes
    full_world_path = os.path.abspath(worldpath).replace('\\', '/')
    
    # Use raw string for the executable path
    commands = [r"C:\Tools\mineways\Mineways.exe", '-m', '-s', full_world_path]
    
    for name in scriptnames:
        commands.append(os.path.join(scriptpath, name) + '.mwscript')

    process = subprocess.Popen(commands,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE,
                               universal_newlines=True)

    stdout, stderr = process.communicate()
    print(stdout)
    print(stderr)

def render_minecraft(world_name, coords_to_read, obj_path, obj_name):
    print("Rendering Minecraft world with Mineways...")
    
    # Ensure output directory exists before Mineways tries to write to it
    if not os.path.exists(obj_path):
        os.makedirs(obj_path, exist_ok=True)
        
    # Use a specific tool path
    tool_dir = r"C:\Tools\mineways"
    
    make_render_script(tool_dir, obj_name, obj_path, obj_name, world_name, coords_to_read)
    make_obj(tool_dir, [obj_name, "close"])
    
    rendered_path = os.path.join(obj_path, obj_name + ".obj")
    return rendered_path