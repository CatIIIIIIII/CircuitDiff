"""
Circuit visualization utilities for SOG condition and generated netlist.
Standalone implementation without external dependencies.
"""

import os
import os.path as osp
import subprocess
import tempfile
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import torch


def render_dot_to_png(dot_text: str) -> bytes:
    """Render DOT text to PNG image bytes."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        dot_path = os.path.join(td, 'g.dot')
        png_path = os.path.join(td, 'g.png')
        with open(dot_path, 'w') as f:
            f.write(dot_text)
        try:
            subprocess.run(['dot', '-Tpng', '-Gdpi=200',
                            dot_path, '-o', png_path], check=True, capture_output=True, text=True)
            with open(png_path, 'rb') as f:
                return f.read()
        except subprocess.CalledProcessError as e:
            print(f"Warning: Graphviz rendering failed: {e}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
            return None
        except FileNotFoundError:
            print("Warning: Could not find 'dot' command. Make sure Graphviz is installed.")
            print("Install with: brew install graphviz (macOS) or apt-get install graphviz (Linux)")
            return None


def visualize_sog_nlst_side_by_side(sog_dataflow, nlst_dataflow, out_dir,
                                     sample_id=0, clock_name=None, save_fig=True):
    """
    Visualize SOG condition and generated netlist side by side.
    
    Args:
        sog_dataflow: dict with SOG dataflow information (from PlaceHolder condition)
        nlst_dataflow: dict with netlist dataflow information (from PlaceHolder)
        out_dir: output directory for saving visualization
        sample_id: sample identifier for naming files
        clock_name: clock signal name (optional)
        save_fig: whether to save figure
    
    Returns:
        path to saved visualization file
    """
    # Create output directory
    os.makedirs(out_dir, exist_ok=True)
    
    # Generate SOG DOT
    sog_dot_path = osp.join(out_dir, 'sog.dot')
    try:
        sog_dot = generate_sog_dot(sog_dataflow, f'SOG_Condition_{sample_id}', clock_name)
        with open(sog_dot_path, 'w') as f:
            f.write(sog_dot)
        print(f"SOG DOT generated successfully, length: {len(sog_dot)}")
    except Exception as e:
        print(f"Error generating SOG DOT: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Generate Netlist DOT
    nlst_dot_path = osp.join(out_dir, 'nlst.dot')
    try:
        nlst_dot = generate_nlst_dot(nlst_dataflow, f'Generated_Netlist_{sample_id}', clock_name)
        with open(nlst_dot_path, 'w') as f:
            f.write(nlst_dot)
        print(f"NLST DOT generated successfully, length: {len(nlst_dot)}")
    except Exception as e:
        print(f"Error generating NLST DOT: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    if save_fig:
        try:
            sog_png = render_dot_to_png(sog_dot)
            nlst_png = render_dot_to_png(nlst_dot)
            
            if sog_png is None or nlst_png is None:
                print("Warning: Could not render DOT files to PNG. DOT files saved but no image generated.")
                return out_dir
            
            with tempfile.TemporaryDirectory() as td:
                lp = os.path.join(td, 'l.png')
                rp = os.path.join(td, 'r.png')
                with open(lp, 'wb') as f:
                    f.write(sog_png)
                with open(rp, 'wb') as f:
                    f.write(nlst_png)
                limg = mpimg.imread(lp)
                rimg = mpimg.imread(rp)

            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            axes[0].imshow(limg)
            axes[0].set_title(f'SOG_Condition_{sample_id}')
            axes[0].axis('off')
            axes[1].imshow(rimg)
            axes[1].set_title(f'Generated_Netlist_{sample_id}')
            axes[1].axis('off')
            out_path = osp.join(out_dir, 'sog_nlst.png')
            fig.tight_layout()
            fig.savefig(out_path, dpi=200)
            plt.close(fig)
            
            return out_path
        except Exception as e:
            print(f"Error creating side-by-side visualization: {e}")
            import traceback
            traceback.print_exc()
            return out_dir
    
    return out_dir


def generate_sog_dot(dataflow, module_name, clock_name=None):
    """Generate DOT file content for SOG graph.
    Uses actual type names from node_info if available, similar to generate_nlst_dot.
    """
    import re as _re
    _dot_ident_re = _re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

    def qid(node_name):
        if isinstance(node_name, str) and _dot_ident_re.match(node_name):
            return node_name
        if isinstance(node_name, str):
            safe = node_name.replace('\\', r'\\').replace('"', r'\"')
            return f'"{safe}"'
        return str(node_name)
    
    def get_node_style_sog(type_name, type_idx):
        """Get node style (color, shape) based on type name for SOG."""
        if type_name is None:
            type_name = f"T{type_idx}"
        
        type_upper = str(type_name).upper()
        
        # INPUT ports - green ellipse, bold
        if type_upper == 'INPUT':
            return {
                'fillcolor': '#90EE90',
                'shape': 'ellipse',
                'style': 'filled,bold',
                'fontsize': 16
            }
        # OUTPUT ports - pink ellipse, bold
        elif type_upper == 'OUTPUT':
            return {
                'fillcolor': '#FFB6C1',
                'shape': 'ellipse',
                'style': 'filled,bold',
                'fontsize': 16
            }
        # Registers - orange
        elif type_upper in ['REG']:
            return {
                'fillcolor': '#FFE4B5',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # PARTSELECT - pink box
        elif type_upper == 'PARTSELECT':
            return {
                'fillcolor': '#FFD1DC',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # POINTER - light blue box
        elif type_upper == 'POINTER':
            return {
                'fillcolor': '#D1F0FF',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # Operators (logic gates, arithmetic) - diamond shape, lavender
        elif type_upper in ['NOT', 'AND', 'OR', 'CONCAT', 'MUX']:
            if type_upper == 'CONCAT':
                return {
                    'fillcolor': '#FFA500',
                    'shape': 'hexagon',
                    'style': 'filled',
                    'fontsize': 12
                }
            else:
                return {
                    'fillcolor': '#E6E6FA',
                    'shape': 'diamond',
                    'style': 'filled',
                    'fontsize': 12
                }
        # Constants - light yellow
        elif type_upper == 'CONST':
            return {
                'fillcolor': '#FFFACD',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # Default (WIRE, OTHER) - light gray box
        else:
            return {
                'fillcolor': '#F0F0F0',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 12
            }

    lines = [
        'digraph dataflow_graph {',
        '    rankdir=TB;',
        '    dpi=300;',
        '    node [shape=box, style=filled, fontname="Arial", fontsize=14];',
        '    edge [fontname="Arial", fontsize=12, penwidth=2];',
        f'    // 模块: {module_name}',
        ''
    ]

    # Extract module info from dataflow
    inputs = list(dataflow.get('input_signals', set()))
    outputs = list(dataflow.get('output_signals', set()))
    regs = list(dataflow.get('reg_signals', set()))
    node_info = dataflow.get('_node_info', {})
    
    # Separate nodes by type for proper ordering
    inputs_list = []
    outputs_list = []
    registers_list = []
    operators_list = []
    partselects_list = []
    pointers_list = []
    constants_list = []
    wires_list = []
    
    # Classify signals
    inputs_set = set(inputs)
    outputs_set = set(outputs)
    pointer_nodes = sorted(list(dataflow.get('pointer_nodes', set())))
    partselect_nodes = sorted(list(dataflow.get('partselect_nodes', set())))
    
    all_signals = sorted(list(dataflow.get('all_signals', set())), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    for sig in all_signals:
        if sig in inputs_set:
            type_name = node_info[sig]['type_name'] if sig in node_info else 'INPUT'
            inputs_list.append((sig, type_name))
        elif sig in outputs_set:
            type_name = node_info[sig]['type_name'] if sig in node_info else 'OUTPUT'
            outputs_list.append((sig, type_name))
        elif sig in regs:
            type_name = node_info[sig]['type_name'] if sig in node_info else 'REG'
            registers_list.append((sig, type_name))
        elif sig in pointer_nodes:
            type_name = node_info[sig]['type_name'] if sig in node_info else 'POINTER'
            pointers_list.append((sig, type_name))
        elif sig in partselect_nodes:
            type_name = node_info[sig]['type_name'] if sig in node_info else 'PARTSELECT'
            partselects_list.append((sig, type_name))
        elif sig in dataflow.get('operators', set()):
            type_name = node_info[sig]['type_name'] if sig in node_info else 'OP'
            operators_list.append((sig, type_name))
        elif sig in dataflow.get('const_signals', set()):
            type_name = node_info[sig]['type_name'] if sig in node_info else 'CONST'
            constants_list.append((sig, type_name))
        else:
            type_name = node_info[sig]['type_name'] if sig in node_info else 'WIRE'
            wires_list.append((sig, type_name))
    
    # Input ports
    for sig, type_name in inputs_list:
        style = get_node_style_sog(type_name, None)
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    # Pointer/Partselect nodes
    for sig, type_name in pointers_list:
        style = get_node_style_sog(type_name, None)
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    for sig, type_name in partselects_list:
        style = get_node_style_sog(type_name, None)
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    # Registers
    for sig, type_name in registers_list:
        style = get_node_style_sog(type_name, None)
        node = f"{sig}_reg" if sig in outputs_set else sig
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(node)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    # Wire signals
    for sig, type_name in wires_list:
        if sig in inputs_set or sig in outputs_set:
            continue
        if sig in pointer_nodes or sig in partselect_nodes:
            continue
        style = get_node_style_sog(type_name, None)
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    # Operators
    for sig, type_name in operators_list:
        style = get_node_style_sog(type_name, None)
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    # Output ports
    for sig, type_name in outputs_list:
        style = get_node_style_sog(type_name, None)
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    # Constants
    for sig, type_name in constants_list:
        style = get_node_style_sog(type_name, None)
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    # Process connections with direction inference (similar to netlist)
    edges = []
    inputs_set = set([sig for sig, _ in inputs_list])
    outputs_set = set([sig for sig, _ in outputs_list])
    
    def get_node_priority_sog(sig):
        """Get priority for direction inference. Higher priority = source, lower = sink."""
        if sig in inputs_set:
            return 100
        if sig in [s for s, _ in constants_list]:
            return 90
        if sig in [s for s, _ in pointers_list]:
            return 80
        if sig in [s for s, _ in partselects_list]:
            return 75
        if sig in [s for s, _ in registers_list]:
            return 50
        if sig in [s for s, _ in operators_list]:
            return 30
        if sig in outputs_set:
            return 10
        return 40  # Default for wires
    
    for s, t, lab, sty in list(dataflow.get('connections', set())):
        if s is None or t is None:
            continue
        
        # Determine direction based on node priorities
        s_priority = get_node_priority_sog(s)
        t_priority = get_node_priority_sog(t)
        
        if s_priority > t_priority:
            src, dst = s, t
        elif t_priority > s_priority:
            src, dst = t, s
        else:
            src, dst = s, t
        
        # Color edges: blue for outputs, red for inputs, black otherwise
        color = 'blue' if (dst in outputs_set) else (
            'red' if (src in inputs_set) else 'black')
        style = sty or 'solid'
        edges.append((src, dst, color, style))
    
    # Clock connections
    for clock_src, clock_dst in sorted(list(dataflow.get('clock_connections', set()))):
        edges.append((clock_src, clock_dst, 'gray', 'dashed'))

    # Output edges
    seen_edges = set()
    unique_edges = []
    for s, t, color, style in edges:
        if (s, t) not in seen_edges:
            seen_edges.add((s, t))
            unique_edges.append((s, t, color, style))
    
    for s, t, color, style in sorted(unique_edges, key=lambda x: (str(x[0]), str(x[1]))):
        lines.append(
            f'    {qid(s)} -> {qid(t)} [style={style}, color={color}, penwidth=2];')

    lines.append('}')
    return '\n'.join(lines)


def generate_nlst_dot(dataflow, module_name, clock_name=None):
    """Generate DOT file content for netlist graph.
    Uses node indices as names and type labels (T{type_idx}) as display labels,
    matching CircuitGraph.visualize() format.
    Applies different colors and shapes based on node types.
    """
    import re as _re
    _dot_ident_re = _re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

    def qid(node_name):
        if isinstance(node_name, str) and _dot_ident_re.match(node_name):
            return node_name
        if isinstance(node_name, str):
            safe = node_name.replace('\\', r'\\').replace('"', r'\"')
            return f'"{safe}"'
        return str(node_name)
    
    def get_node_style(type_name, type_idx):
        """Get node style (color, shape) based on type name."""
        if type_name is None:
            type_name = f"T{type_idx}"
        
        type_upper = str(type_name).upper()
        
        # INPUT ports - green ellipse, bold
        if type_upper == 'INPUT':
            return {
                'fillcolor': '#90EE90',
                'shape': 'ellipse',
                'style': 'filled,bold',
                'fontsize': 16
            }
        # OUTPUT ports - pink ellipse, bold
        elif type_upper == 'OUTPUT':
            return {
                'fillcolor': '#FFB6C1',
                'shape': 'ellipse',
                'style': 'filled,bold',
                'fontsize': 16
            }
        # Registers (DFF, DLH, DLL) - orange
        elif type_upper in ['DFF', 'REG', 'DLH', 'DLL']:
            return {
                'fillcolor': '#FFE4B5',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # PARTSELECT - pink box
        elif type_upper == 'PARTSELECT':
            return {
                'fillcolor': '#FFD1DC',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # POINTER - light blue box
        elif type_upper == 'POINTER':
            return {
                'fillcolor': '#D1F0FF',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # Operators (logic gates, arithmetic) - diamond shape, lavender
        elif type_upper in ['NOT', 'AND', 'OR', 'XOR', 'NOR', 'XNOR', 'NAND',
                             'AOI', 'OAI', 'CONCAT', 'MUX', 'BUF', 'INV', 'FA', 'HA']:
            return {
                'fillcolor': '#E6E6FA',
                'shape': 'diamond',
                'style': 'filled',
                'fontsize': 12
            }
        # Constants - light yellow
        elif type_upper == 'CONST':
            return {
                'fillcolor': '#FFFACD',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # SOG-specific types
        elif type_upper == 'COMBINATIONAL':
            return {
                'fillcolor': '#DDA0DD',  # plum
                'shape': 'diamond',
                'style': 'filled',
                'fontsize': 12
            }
        elif type_upper == 'SEQUENTIAL':
            return {
                'fillcolor': '#F0E68C',  # khaki
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        elif type_upper == 'MEMORY':
            return {
                'fillcolor': '#87CEEB',  # sky blue
                'shape': 'box',
                'style': 'filled,rounded',
                'fontsize': 14
            }
        elif type_upper == 'LOGIC_BLOCK':
            return {
                'fillcolor': '#98FB98',  # pale green
                'shape': 'diamond',
                'style': 'filled',
                'fontsize': 12
            }
        elif type_upper == 'INTERFACE':
            return {
                'fillcolor': '#FFA07A',  # light salmon
                'shape': 'ellipse',
                'style': 'filled,bold',
                'fontsize': 14
            }
        elif type_upper == 'CONTROL':
            return {
                'fillcolor': '#DDA0DD',  # plum
                'shape': 'hexagon',
                'style': 'filled',
                'fontsize': 12
            }
        elif type_upper == 'ARITHMETIC':
            return {
                'fillcolor': '#F0E68C',  # khaki
                'shape': 'diamond',
                'style': 'filled',
                'fontsize': 12
            }
        elif type_upper == 'SPECIAL':
            return {
                'fillcolor': '#FFD700',  # gold
                'shape': 'star',
                'style': 'filled',
                'fontsize': 14
            }
        # INPUT_HIGH (SOG input) - light green
        elif type_upper == 'INPUT_HIGH':
            return {
                'fillcolor': '#B0E0B0',  # light green
                'shape': 'ellipse',
                'style': 'filled,bold',
                'fontsize': 16
            }
        # OUTPUT_HIGH (SOG output) - light pink
        elif type_upper == 'OUTPUT_HIGH':
            return {
                'fillcolor': '#FFB6C1',  # light pink
                'shape': 'ellipse',
                'style': 'filled,bold',
                'fontsize': 16
            }
        # REG_HIGH (SOG register) - light orange
        elif type_upper == 'REG_HIGH':
            return {
                'fillcolor': '#FFE4B5',  # light orange
                'shape': 'box',
                'style': 'filled',
                'fontsize': 14
            }
        # Default (WIRE, OTHER) - light blue box
        else:
            return {
                'fillcolor': '#E8F4FD',
                'shape': 'box',
                'style': 'filled',
                'fontsize': 12
            }

    lines = [
        'digraph netlist_graph {',
        '    rankdir=TB;',
        '    dpi=300;',
        '    node [shape=box, style=filled, fontname="Arial", fontsize=14];',
        '    edge [fontname="Arial", fontsize=12, penwidth=2];',
        f'    // Netlist: {module_name}',
        ''
    ]

    # Get all signals and their type information
    all_signals = sorted(list(dataflow.get('all_signals', set())), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    node_info = dataflow.get('_node_info', {})
    
    # Separate nodes by type for proper ordering
    inputs = []
    outputs = []
    registers = []
    operators = []
    partselects = []
    pointers = []
    constants = []
    wires = []
    
    for sig in all_signals:
        if sig in node_info:
            type_name = node_info[sig]['type_name']
            type_label = node_info[sig]['type_label']
            type_upper = str(type_name).upper() if type_name else ''
            
            if type_upper == 'INPUT':
                inputs.append((sig, type_label))
            elif type_upper == 'OUTPUT':
                outputs.append((sig, type_label))
            elif type_upper in ['DFF', 'REG', 'DLH', 'DLL']:
                registers.append((sig, type_label, type_name))
            elif type_upper == 'PARTSELECT':
                partselects.append((sig, type_label))
            elif type_upper == 'POINTER':
                pointers.append((sig, type_label))
            elif type_upper in ['NOT', 'AND', 'OR', 'XOR', 'NOR', 'XNOR', 'NAND',
                                 'AOI', 'OAI', 'CONCAT', 'MUX', 'BUF', 'INV', 'FA', 'HA']:
                operators.append((sig, type_label))
            elif type_upper == 'CONST':
                constants.append((sig, type_label))
            else:
                wires.append((sig, type_label))
        else:
            wires.append((sig, sig))
    
    # Add nodes in order (matching nlst_visualizer.py)
    # Input ports
    for sig, type_label in inputs:
        type_name = node_info[sig]['type_name'] if sig in node_info else 'INPUT'
        style = get_node_style(type_name, None)  # Use actual type_name for correct styling
        # Use actual type name instead of T{type_idx}
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')

    # Pointer/Partselect nodes
    for sig, type_label in pointers:
        type_name = node_info[sig]['type_name'] if sig in node_info else 'POINTER'
        style = get_node_style(type_name, None)  # Use actual type_name for correct styling
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')

    for sig, type_label in partselects:
        type_name = node_info[sig]['type_name'] if sig in node_info else 'PARTSELECT'
        style = get_node_style(type_name, None)  # Use actual type_name for correct styling
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')

    # Registers
    for sig, type_label, type_name in registers:
        style = get_node_style(type_name, None)
        # Use actual type name (e.g., 'DFF', 'DLH', 'DLL')
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')

    # Wire signals
    for sig, type_label in wires:
        type_name = node_info[sig]['type_name'] if sig in node_info else 'WIRE'
        style = get_node_style(type_name, None)  # Use actual type_name for correct styling
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')

    # Operators
    for sig, type_label in operators:
        # Get actual type name (e.g., 'NOT', 'AND', 'XOR', etc.)
        type_name = node_info[sig]['type_name'] if sig in node_info else None
        # Use actual type name to get correct style (diamond shape)
        style = get_node_style(type_name, None) if type_name else get_node_style('OP', None)
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')

    # Output ports
    for sig, type_label in outputs:
        type_name = node_info[sig]['type_name'] if sig in node_info else 'OUTPUT'
        style = get_node_style(type_name, None)  # Use actual type_name for correct styling
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')
    
    # Constants
    for sig, type_label in constants:
        style = get_node_style('CONST', None)
        type_name = node_info[sig]['type_name'] if sig in node_info else 'CONST'
        label = f"{sig}\\n({type_name})" if type_name else sig
        lines.append(
            f'    {qid(sig)} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'shape={style["shape"]}, style="{style["style"]}", fontsize={style["fontsize"]}];')

    # Process connections with direction inference based on node types
    edges = []
    outputs_set = set([sig for sig, _ in outputs])
    inputs_set = set([sig for sig, _ in inputs])
    
    # Define node type priority for direction inference (higher = earlier in dataflow)
    # Priority order: INPUT/CONST > POINTER/PARTSELECT > REG > OP > OUTPUT
    def get_node_priority(sig):
        """Get priority for direction inference. Higher priority = source, lower = sink."""
        if sig in inputs_set:
            return 100  # Highest priority (sources)
        if sig in [s for s, _ in constants]:
            return 90   # Constants are sources
        if sig in [s for s, _ in pointers]:
            return 80   # Pointers are intermediate sources
        if sig in [s for s, _ in partselects]:
            return 75   # Partselects are intermediate sources
        if sig in [s for s, _, _ in registers]:
            return 50   # Registers are intermediate
        if sig in [s for s, _ in operators]:
            return 30   # Operators process data
        if sig in outputs_set:
            return 10   # Lowest priority (sinks)
        # Default for wires and others
        if sig in node_info:
            type_name = str(node_info[sig].get('type_name', '')).upper()
            if type_name == 'INPUT':
                return 100
            elif type_name == 'CONST':
                return 90
            elif type_name in ['POINTER']:
                return 80
            elif type_name == 'PARTSELECT':
                return 75
            elif type_name in ['DFF', 'REG', 'DLH', 'DLL']:
                return 50
            elif type_name in ['NOT', 'AND', 'OR', 'XOR', 'NOR', 'XNOR', 'NAND',
                                'AOI', 'OAI', 'CONCAT', 'MUX', 'BUF', 'INV', 'FA', 'HA']:
                return 30
            elif type_name == 'OUTPUT':
                return 10
        return 40  # Default for wires
    
    for s, t, lab, sty in list(dataflow.get('connections', set())):
        if s is None or t is None:
            continue
        
        # Determine direction based on node priorities
        s_priority = get_node_priority(s)
        t_priority = get_node_priority(t)
        
        # If priorities are equal, keep original direction (s -> t)
        if s_priority > t_priority:
            # s has higher priority, so s -> t is correct
            src, dst = s, t
        elif t_priority > s_priority:
            # t has higher priority, so reverse: t -> s
            src, dst = t, s
        else:
            # Equal priority, keep original direction
            src, dst = s, t
        
        # Color edges: blue for outputs, red for inputs, black otherwise
        color = 'blue' if (dst in outputs_set) else (
            'red' if (src in inputs_set) else 'black')
        style = sty or 'solid'
        edges.append((src, dst, color, style))

    # Deduplicate edges
    seen_edges = set()
    unique_edges = []
    for s, t, color, style in edges:
        if (s, t) not in seen_edges:
            seen_edges.add((s, t))
            unique_edges.append((s, t, color, style))

    # Output edges
    for s, t, color, style in sorted(unique_edges, key=lambda x: (str(x[0]), str(x[1]))):
        lines.append(
            f'    {qid(s)} -> {qid(t)} [style={style}, color={color}, penwidth=2];')

    lines.append('}')
    return '\n'.join(lines)


def placeholders_to_dataflow(z_t, dataset_infos, graph_idx=0, is_condition=False):
    """
    Convert PlaceHolder data to dataflow format compatible with visualization.
    
    Args:
        z_t: PlaceHolder object containing graph data
        dataset_infos: dataset information object
        graph_idx: index of graph in batch
        is_condition: whether this is SOG condition data
    
    Returns:
        dict: dataflow dictionary compatible with visualization
    """
    if is_condition:
        # Extract SOG condition data
        X = z_t.condition_X[graph_idx] if hasattr(z_t, 'condition_X') and z_t.condition_X is not None else None
        E = z_t.condition_E[graph_idx] if hasattr(z_t, 'condition_E') and z_t.condition_E is not None else None
        node_mask = z_t.condition_node_mask[graph_idx] if hasattr(z_t, 'condition_node_mask') and z_t.condition_node_mask is not None else None
        encoder = dataset_infos.sog_node_encoder if hasattr(dataset_infos, 'sog_node_encoder') else None
    else:
        # Extract netlist data
        X = z_t.X[graph_idx] if hasattr(z_t, 'X') else None
        E = z_t.E[graph_idx] if hasattr(z_t, 'E') else None
        node_mask = z_t.node_mask[graph_idx] if hasattr(z_t, 'node_mask') else None
        encoder = dataset_infos.atom_decoder if hasattr(dataset_infos, 'atom_decoder') else None
    
    if X is None or node_mask is None:
        return None
    
    # Get number of nodes
    n_nodes = node_mask.sum().item()
    if n_nodes == 0:
        return None
    
    # Extract node types
    if X.dim() > 1 and X.shape[-1] > 1:
        # One-hot encoded: get argmax
        node_types = torch.argmax(X[:n_nodes], dim=-1).cpu().numpy()
    else:
        # Already discrete
        node_types = X[:n_nodes].cpu().numpy().flatten()
    
    # Extract edges
    if E is not None and E.dim() >= 2:
        # Get edge matrix for this graph
        E_matrix = E[:n_nodes, :n_nodes]
        if E_matrix.dim() > 2:
            # One-hot encoded edges: get argmax
            E_matrix = torch.argmax(E_matrix, dim=-1)
        
        # Convert to edge list
        edge_list = []
        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                if E_matrix[i, j].item() > 0:  # Edge exists
                    edge_list.append((i, j))
    else:
        edge_list = []
    
    # Convert to dataflow format
    dataflow = {
        'connections': set(),
        'clock_connections': set(),
        'signals': set(),
        'all_signals': set(),
        'wire_signals': set(),
        'reg_signals': set(),
        'port_signals': set(),
        'input_signals': set(),
        'output_signals': set(),
        'internal_signals': set(),
        'operators': set(),
        'const_signals': set(),
        'bit_slices': set(),
        'pointer_nodes': set(),
        'partselect_nodes': set(),
    }
    
    # Map node indices to signal names
    node_to_signal = {}
    for i in range(n_nodes):
        node_type_idx = int(node_types[i])
        type_name = None
        
        # Get type name from encoder
        if encoder is not None:
            if isinstance(encoder, dict):
                # Dictionary encoder: reverse lookup
                for name, idx in encoder.items():
                    if idx == node_type_idx:
                        type_name = name
                        break
            elif isinstance(encoder, list):
                # List encoder: direct index
                if node_type_idx < len(encoder):
                    type_name = encoder[node_type_idx]
        
        if type_name is None:
            type_name = f"NODE_{node_type_idx}"
        
        # Use node index as signal name (unique identifier)
        signal_name = f"N{i}"  # Node index as unique identifier
        node_to_signal[i] = signal_name
        dataflow['all_signals'].add(signal_name)
        dataflow['signals'].add(signal_name)
        
        # Store type information for visualization
        # Use the same format as CircuitGraph.visualize: T{type_idx}
        # But also store the decoded type name
        type_label = f"T{node_type_idx}"  # Same format as CircuitGraph.visualize
        type_display_name = type_name if type_name else f"T{node_type_idx}"
        
        # Store mapping: signal_name -> (type_label, type_idx, type_display_name)
        if '_node_info' not in dataflow:
            dataflow['_node_info'] = {}
        dataflow['_node_info'][signal_name] = {
            'type_label': type_label,  # T{type_idx} format
            'type_display_name': type_display_name,  # Actual type name like 'DFF', 'XOR'
            'type_idx': node_type_idx,
            'type_name': type_name
        }
        
        # Classify signals based on type name
        type_upper = str(type_name).upper() if type_name else ''
        if 'INPUT' in type_upper:
            dataflow['input_signals'].add(signal_name)
            dataflow['port_signals'].add(signal_name)
        elif 'OUTPUT' in type_upper:
            dataflow['output_signals'].add(signal_name)
            dataflow['port_signals'].add(signal_name)
        elif 'REG' in type_upper or 'DFF' in type_upper:
            dataflow['reg_signals'].add(signal_name)
            dataflow['internal_signals'].add(signal_name)
        elif 'OP' in type_upper or 'CONCAT' in type_upper or 'MUX' in type_upper:
            dataflow['operators'].add(signal_name)
        else:
            dataflow['wire_signals'].add(signal_name)
            dataflow['internal_signals'].add(signal_name)
    
    # Add connections
    for i, j in edge_list:
        if i in node_to_signal and j in node_to_signal:
            src = node_to_signal[i]
            dst = node_to_signal[j]
            dataflow['connections'].add((src, dst, None, 'solid'))
    
    return dataflow


def graph_to_dataflow(graph, dataset_infos):
    """
    Convert CircuitGraph object to dataflow format.
    Preserves the exact same structure as CircuitGraph.visualize().
    
    Args:
        graph: CircuitGraph object with node_types and edge_types
        dataset_infos: dataset information object
    
    Returns:
        dict: dataflow dictionary compatible with visualization
    """
    dataflow = {
        'connections': set(),
        'clock_connections': set(),
        'signals': set(),
        'all_signals': set(),
        'wire_signals': set(),
        'reg_signals': set(),
        'port_signals': set(),
        'input_signals': set(),
        'output_signals': set(),
        'internal_signals': set(),
        'operators': set(),
        'const_signals': set(),
        'bit_slices': set(),
        'pointer_nodes': set(),
        'partselect_nodes': set(),
    }
    
    # Get encoder for decoding node types
    # atom_decoder is a list: ['INPUT', 'OUTPUT', 'POINTER', 'DFF', ...]
    encoder = dataset_infos.atom_decoder if hasattr(dataset_infos, 'atom_decoder') else None
    
    # Map node indices to signal names - use node index as name, type name as label
    node_to_signal = {}
    n_nodes = graph.num_nodes
    
    for i in range(n_nodes):
        # Get node type index (e.g., 3, 10, etc.)
        node_type_idx = int(graph.node_types[i].item() if hasattr(graph.node_types[i], 'item') else graph.node_types[i])
        
        # Decode type name from encoder (atom_decoder is a list)
        type_name = None
        if encoder and isinstance(encoder, list) and node_type_idx < len(encoder):
            type_name = encoder[node_type_idx]
        
        # Use node index as signal name (unique identifier)
        # Format: node_index -> signal_name (for edges)
        signal_name = f"N{i}"  # Node index as unique identifier
        node_to_signal[i] = signal_name
        dataflow['all_signals'].add(signal_name)
        dataflow['signals'].add(signal_name)
        
        # Store type information for visualization
        # Use the same format as CircuitGraph.visualize: T{type_idx}
        # But also store the decoded type name
        type_label = f"T{node_type_idx}"  # Same format as CircuitGraph.visualize
        type_display_name = type_name if type_name else f"T{node_type_idx}"
        
        # Store mapping: signal_name -> (type_label, type_idx, type_display_name)
        if '_node_info' not in dataflow:
            dataflow['_node_info'] = {}
        dataflow['_node_info'][signal_name] = {
            'type_label': type_label,  # T{type_idx} format
            'type_display_name': type_display_name,  # Actual type name like 'DFF', 'XOR'
            'type_idx': node_type_idx,
            'type_name': type_name
        }
        
        # All nodes are treated as wire signals to preserve structure
        dataflow['wire_signals'].add(signal_name)
    
    # Add connections from edge matrix - use the same logic as CircuitGraph.visualize()
    edge_types = graph.edge_types
    for i in range(n_nodes):
        for j in range(i+1, n_nodes):  # Only upper triangle, same as CircuitGraph.visualize()
            edge_val = edge_types[i, j].item() if hasattr(edge_types[i, j], 'item') else edge_types[i, j]
            if edge_val > 0:  # Edge exists - same condition as CircuitGraph.visualize()
                if i in node_to_signal and j in node_to_signal:
                    src = node_to_signal[i]
                    dst = node_to_signal[j]
                    dataflow['connections'].add((src, dst, None, 'solid'))
    
    return dataflow
