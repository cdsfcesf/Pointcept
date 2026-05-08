from flask import Flask, jsonify, render_template_string
from flask_cors import CORS
import threading
import numpy as np
import open3d as o3d
import time
import matplotlib.pyplot as plt
from queue import Queue
from functools import partial
import torch

app = Flask(__name__)
CORS(app)

# Embedded HTML/JS frontend
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Point Cloud Segmentation</title>
    <style>
        body { margin: 0; font-family: Arial, sans-serif; overflow: hidden; }
        #container { 
            width: 100vw; 
            height: 100vh; 
            display: grid;
            grid-template-columns: 1fr 1fr 1fr 1fr;
            grid-template-rows: 1fr 1fr;
            gap: 0px;
            background: #fff;
        }
        .viewport {
            position: relative;
            background: #fff;
            border: 1px solid #000;
            box-sizing: border-box;
        }
        .viewport-label {
            position: absolute;
            top: 10px;
            left: 10px;
            background: rgba(255,255,255,0.9);
            padding: 5px 10px;
            border-radius: 4px;
            font-size: 14px;
            font-weight: bold;
            z-index: 10;
        }
        #controls {
            position: fixed;
            top: 10px;
            right: 10px;
            background: rgba(255, 255, 255, 0.95);
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.3);
            max-width: 350px;
            z-index: 100;
            transition: transform 0.3s ease;
        }
        #controls.collapsed {
            transform: translateX(calc(100% - 40px));
        }
        #controls.collapsed .collapsible-content {
            display: none;
        }
        #collapseBtn {
            position: absolute;
            left: -35px;
            top: 10px;
            width: 35px;
            height: 35px;
            background: rgba(255, 255, 255, 0.95);
            border: none;
            border-radius: 4px 0 0 4px;
            cursor: pointer;
            font-size: 18px;
            box-shadow: -2px 2px 5px rgba(0,0,0,0.2);
        }
        #collapseBtn:hover {
            background: rgba(255, 255, 255, 1);
        }
        button {
            padding: 10px 20px; margin: 5px 5px 5px 0;
            border: none; border-radius: 4px; cursor: pointer;
            background: #4CAF50; color: white; font-size: 14px;
        }
        button:hover { background: #45a049; }
        button:disabled { background: #cccccc; cursor: not-allowed; }
        .info { 
            margin-top: 10px; padding: 10px;
            font-size: 13px; background: #f0f0f0; border-radius: 4px;
        }
        .controls-hint {
            font-size: 11px;
            color: #666;
            margin-top: 5px;
            line-height: 1.4;
        }
        .hint {
            font-size: 14px; font-weight: bold;
            color: #333; margin-bottom: 10px;
        }
        #status {
            margin-top: 10px; padding: 8px;
            background: #e3f2fd; border-radius: 4px;
            font-size: 12px;
        }
        #legend {
            margin-top: 10px;
            padding: 10px;
            background: #f5f5f5;
            border-radius: 4px;
            font-size: 12px;
        }
        #legend h4 {
            margin: 0 0 8px 0;
            font-size: 13px;
            font-weight: bold;
        }
        .legend-item {
            display: flex;
            align-items: center;
            margin: 4px 0;
        }
        .legend-color {
            width: 20px;
            height: 20px;
            border-radius: 3px;
            margin-right: 8px;
            border: 1px solid #ccc;
        }
        .legend-label {
            font-size: 12px;
        }
    </style>
</head>
<body>
    <div id="container">
        <div class="viewport" id="viewport1">
            <div class="viewport-label">Ground Truth</div>
        </div>
        <div class="viewport" id="viewport0">
            <div class="viewport-label">Prediction (Click to Select)</div>
        </div>
        <div class="viewport" id="viewport2">
            <div class="viewport-label">Prediction (Original cbims label)</div>
        </div>
        <div class="viewport" id="viewport6">
            <div class="viewport-label">GT instance mask</div>
        </div>
        <div class="viewport" id="viewport4">
            <div class="viewport-label">Original Point Cloud</div>
        </div>
        <div class="viewport" id="viewport3">
            <div class="viewport-label">Error Map</div>
        </div>
        <div class="viewport" id="viewport5">
            <div class="viewport-label">Feature Map</div>
        </div>
        <div class="viewport" id="viewport7">
            <div class="viewport-label">Pred mask</div>
        </div>
    </div>
    
    <div id="controls">
        <button id="collapseBtn">◀</button>
        <div class="collapsible-content">
            <h3>Point Cloud Segmentation</h3>
            <div class="hint" id="hint">Waiting for training script...</div>
            <div class="info">
                Selected Points: <span id="count">0</span><br>
                Click on prediction points to mark as negative examples.<br>
                All viewports rotate together.
                <div class="controls-hint">
                    • Left drag: Rotate<br>
                    • Right drag / Ctrl+drag: Pan<br>
                    • Scroll: Zoom
                </div>
            </div>
            <div>
                <button id="submit" disabled>Submit Selection</button>
                <button id="clear">Clear Selection</button>
            </div>
            <div id="legend"></div>
            <div id="status"></div>
        </div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
        let scenes = [], cameras = [], renderers = [];
        let pointClouds = [];
        let selectedPointsGroup;
        let highlightPointsGroup;
        let instanceLabels = []; // Store label sprites for ground truth panel
        let raycaster, mouse;
        let selectedIndices = [];
        let originalColors = [];
        let isWaitingForData = true;
        let syncRotation = { x: 0, y: 0 };
        let syncPosition = { x: 0, y: 0 };
        let rotationOrder = 'YXZ'; // Rotate around Y (vertical) first, then X (horizontal)

        function init() {
            raycaster = new THREE.Raycaster();
            raycaster.params.Points.threshold = 0.05;
            mouse = new THREE.Vector2();
            
            // Create viewports
            const viewportIds = ['viewport0', 'viewport1', 'viewport2', 'viewport3', 'viewport4', 'viewport5', 'viewport6', 'viewport7'];
            
            viewportIds.forEach((id, index) => {
                const container = document.getElementById(id);
                const rect = container.getBoundingClientRect();
                
                // Scene
                const scene = new THREE.Scene();
                scene.background = new THREE.Color(0xffffff);
                scenes.push(scene);
                
                // Camera
                const camera = new THREE.PerspectiveCamera(
                    75, 
                    rect.width / rect.height, 
                    0.1, 
                    1000
                );
                camera.position.z = 5;
                cameras.push(camera);
                
                // Renderer
                const renderer = new THREE.WebGLRenderer({ antialias: true });
                renderer.setSize(rect.width, rect.height);
                container.appendChild(renderer.domElement);
                renderers.push(renderer);
                
                // Grid helper removed for clean white background
                
                // Click only on first viewport (prediction)
                if (index === 0) {
                    renderer.domElement.addEventListener('click', (e) => onClick(e, index));
                }
                
                // Mouse move for all viewports
                renderer.domElement.addEventListener('mousemove', (e) => onMouseMove(e, container));
            });
            
            // Synchronized rotation controls for all viewports
            renderers.forEach(renderer => setupRotationControls(renderer.domElement));
            
            window.addEventListener('resize', onResize);
            
            document.getElementById('submit').addEventListener('click', submitSelection);
            document.getElementById('clear').addEventListener('click', clearSelection);
            
            // Collapse button
            document.getElementById('collapseBtn').addEventListener('click', toggleCollapse);
            
            pollForData();
            animate();
        }

        function toggleCollapse() {
            const controls = document.getElementById('controls');
            const btn = document.getElementById('collapseBtn');
            
            controls.classList.toggle('collapsed');
            
            if (controls.classList.contains('collapsed')) {
                btn.textContent = '▶';
            } else {
                btn.textContent = '◀';
            }
        }

        function setupRotationControls(canvas) {
            let isDragging = false;
            let isPanning = false;
            let prevMouse = {x: 0, y: 0};
            
            canvas.addEventListener('mousedown', (e) => {
                if (e.button === 2 || e.ctrlKey || e.metaKey) {
                    // Right click or Ctrl+click (Cmd+click on Mac) for panning
                    isPanning = true;
                    e.preventDefault();
                } else if (e.button === 0) {
                    // Left click for rotation
                    isDragging = true;
                }
            });
            
            canvas.addEventListener('mouseup', () => {
                isDragging = false;
                isPanning = false;
            });
            
            canvas.addEventListener('mouseleave', () => {
                isDragging = false;
                isPanning = false;
            });
            
            // Disable context menu on right click
            canvas.addEventListener('contextmenu', (e) => {
                e.preventDefault();
            });
            
            canvas.addEventListener('mousemove', (e) => {
                const deltaX = e.clientX - prevMouse.x;
                const deltaY = e.clientY - prevMouse.y;
                
                if (isPanning && pointClouds[0]) {
                    // Pan all point clouds
                    const panSpeed = 0.005;
                    syncPosition.x += deltaX * panSpeed;
                    syncPosition.y -= deltaY * panSpeed;
                    
                    pointClouds.forEach(pc => {
                        if (pc) {
                            pc.position.x = syncPosition.x;
                            pc.position.y = syncPosition.y;
                        }
                    });
                    
                    // Also pan the selected points group
                    if (selectedPointsGroup) {
                        selectedPointsGroup.position.x = syncPosition.x;
                        selectedPointsGroup.position.y = syncPosition.y;
                    }
                    if (highlightPointsGroup) {
                        highlightPointsGroup.position.x = syncPosition.x;
                        highlightPointsGroup.position.y = syncPosition.y;
                    }
                } else if (isDragging && pointClouds[0]) {
                    // Rotate all point clouds
                    syncRotation.y += deltaX * 0.01;
                    syncRotation.x += deltaY * 0.01;
                    
                    pointClouds.forEach(pc => {
                        if (pc) {
                            pc.rotation.order = rotationOrder;
                            pc.rotation.y = syncRotation.y;
                            pc.rotation.x = syncRotation.x;
                        }
                    });
                    
                    // Also rotate the selected points group
                    if (selectedPointsGroup) {
                        selectedPointsGroup.rotation.order = rotationOrder;
                        selectedPointsGroup.rotation.y = syncRotation.y;
                        selectedPointsGroup.rotation.x = syncRotation.x;
                    }
                    if (highlightPointsGroup) {
                        highlightPointsGroup.rotation.order = rotationOrder;
                        highlightPointsGroup.rotation.y = syncRotation.y;
                        highlightPointsGroup.rotation.x = syncRotation.x;
                    }
                }
                
                prevMouse = {x: e.clientX, y: e.clientY};
            });
            
            canvas.addEventListener('wheel', (e) => {
                e.preventDefault();
                cameras.forEach(camera => {
                    camera.position.z += e.deltaY * 0.01;
                    camera.position.z = Math.max(1, Math.min(20, camera.position.z));
                });
            });
        }

        function animate() {
            requestAnimationFrame(animate);
            scenes.forEach((scene, i) => {
                renderers[i].render(scene, cameras[i]);
            });
        }

        function onMouseMove(event, container) {
            const rect = container.getBoundingClientRect();
            mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
            mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
        }

        function onClick(event, viewportIndex) {
            if (!pointClouds[0] || isWaitingForData) return;
            
            // Only select on Ctrl+click (or Cmd+click on Mac) to prevent misclicks while dragging
            if (!event.ctrlKey && !event.metaKey) return;
            
            const container = document.getElementById('viewport0');
            const rect = container.getBoundingClientRect();
            mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
            mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
            
            raycaster.setFromCamera(mouse, cameras[0]);
            const intersects = raycaster.intersectObject(pointClouds[0]);
            
            if (intersects.length > 0) {
                const idx = intersects[0].index;
                if (!selectedIndices.includes(idx)) {
                    selectedIndices.push(idx);
                    
                    // Get the position of the selected point
                    const positions = pointClouds[0].geometry.attributes.position;
                    const x = positions.getX(idx);
                    const y = positions.getY(idx);
                    const z = positions.getZ(idx);
                    
                    // Create a sphere at this position (0.5x smaller)
                    const sphereGeometry = new THREE.SphereGeometry(0.04, 16, 16);
                    const sphereMaterial = new THREE.MeshBasicMaterial({ color: 0xff0000 });
                    const sphere = new THREE.Mesh(sphereGeometry, sphereMaterial);
                    sphere.position.set(x, y, z);
                    sphere.userData.pointIndex = idx;
                    
                    selectedPointsGroup.add(sphere);
                    
                    updateUI();
                }
            }
        }

        function onResize() {
            const viewportIds = ['viewport0', 'viewport1', 'viewport2', 'viewport3', 'viewport4', 'viewport5', 'viewport6', 'viewport7'];
            viewportIds.forEach((id, i) => {
                const container = document.getElementById(id);
                const rect = container.getBoundingClientRect();
                cameras[i].aspect = rect.width / rect.height;
                cameras[i].updateProjectionMatrix();
                renderers[i].setSize(rect.width, rect.height);
            });
        }

        function pollForData() {
            fetch('/get_data')
                .then(r => r.json())
                .then(data => {
                    if (data.ready) {
                        createPointClouds(data.point_clouds);
                        createHighlightPoints(data.highlight_indices);
                        createInstanceLabels(data.instances);
                        updateLegend(data.legend);
                        document.getElementById('hint').textContent = data.hint || 'Select negative examples';
                        document.getElementById('status').textContent = 
                            `Iteration ${data.iteration}: ${data.num_points} points loaded`;
                        document.getElementById('submit').disabled = false;
                        isWaitingForData = false;
                    } else {
                        setTimeout(pollForData, 500);
                    }
                })
                .catch(() => setTimeout(pollForData, 500));
        }

        function updateLegend(legendData) {
            const legendDiv = document.getElementById('legend');
            
            if (!legendData || legendData.length === 0) {
                legendDiv.innerHTML = '';
                return;
            }
            
            let html = '<h4>Color Legend</h4>';
            legendData.forEach(item => {
                const label = item[0];
                const color = item[1];
                const r = Math.round(color[0] * 255);
                const g = Math.round(color[1] * 255);
                const b = Math.round(color[2] * 255);
                const colorStyle = `rgb(${r}, ${g}, ${b})`;
                
                html += `
                    <div class="legend-item">
                        <div class="legend-color" style="background-color: ${colorStyle};"></div>
                        <div class="legend-label">${label}</div>
                    </div>
                `;
            });
            
            legendDiv.innerHTML = html;
        }

        function createPointClouds(cloudData) {
            // Remove existing point clouds
            pointClouds.forEach((pc, i) => {
                if (pc) scenes[i].remove(pc);
            });
            pointClouds = [];
            instanceLabels = [];
            
            // Remove old selected points group if exists
            if (selectedPointsGroup) {
                scenes[0].remove(selectedPointsGroup);
            }
            if (highlightPointsGroup) {
                scenes[5].remove(highlightPointsGroup);
            }
            
            // Create new group for selected point spheres
            selectedPointsGroup = new THREE.Group();
            selectedPointsGroup.rotation.order = rotationOrder;
            selectedPointsGroup.rotation.y = syncRotation.y;
            selectedPointsGroup.rotation.x = syncRotation.x;
            selectedPointsGroup.position.x = syncPosition.x;
            selectedPointsGroup.position.y = syncPosition.y;
            scenes[0].add(selectedPointsGroup);

            // Create new group for highlighted points
            highlightPointsGroup = new THREE.Group();
            highlightPointsGroup.rotation.order = rotationOrder;
            highlightPointsGroup.rotation.y = syncRotation.y;
            highlightPointsGroup.rotation.x = syncRotation.x;
            highlightPointsGroup.position.x = syncPosition.x;
            highlightPointsGroup.position.y = syncPosition.y;
            scenes[5].add(highlightPointsGroup);
            
            // Store original colors from prediction (first cloud)
            originalColors = cloudData[0].colors.map(c => [...c]);
            
            // Create point clouds for each viewport
            cloudData.forEach((data, i) => {
                const geometry = new THREE.BufferGeometry();
                geometry.setAttribute('position', 
                    new THREE.Float32BufferAttribute(data.positions.flat(), 3));
                geometry.setAttribute('color', 
                    new THREE.Float32BufferAttribute(data.colors.flat(), 3));
                
                const material = new THREE.PointsMaterial({
                    size: 0.05,
                    vertexColors: true
                });
                
                const pointCloud = new THREE.Points(geometry, material);
                pointCloud.rotation.order = rotationOrder;
                pointCloud.rotation.y = syncRotation.y;
                pointCloud.rotation.x = syncRotation.x;
                pointCloud.position.x = syncPosition.x;
                pointCloud.position.y = syncPosition.y;
                
                scenes[i].add(pointCloud);
                pointClouds.push(pointCloud);
            });
            
            selectedIndices = [];
            updateUI();
        }

        const HIGHLIGHT_PALETTE = {
            picked: 0xff0000,
            center: 0x00d5ff,
            region: 0xff4fd8,
            wall_floor: 0x0000ff,
        };

        function createHighlightPoints(highlightIndices) {
            if (!highlightPointsGroup || !pointClouds[0]) return;
            if (!highlightIndices) return;

            const positions = pointClouds[0].geometry.attributes.position;
            const sphereGeometry = new THREE.SphereGeometry(0.05, 12, 12);

            function addHighlightSpheres(indices, colorHex) {
                if (!indices || indices.length === 0) return;
                const material = new THREE.MeshStandardMaterial({
                    color: colorHex,
                    emissive: colorHex,
                    emissiveIntensity: 1.2,
                });
                indices.forEach(idx => {
                    if (idx < 0 || idx >= positions.count) return;
                    const x = positions.getX(idx);
                    const y = positions.getY(idx);
                    const z = positions.getZ(idx);
                    const sphere = new THREE.Mesh(sphereGeometry, material);
                    sphere.position.set(x, y, z);
                    highlightPointsGroup.add(sphere);
                });
            }

            if (Array.isArray(highlightIndices)) {
                if (highlightIndices.length === 0) return;
                addHighlightSpheres(highlightIndices, 0xff0000);
                return;
            }

            if (typeof highlightIndices === 'object') {
                Object.keys(highlightIndices).forEach(key => {
                    const indices = highlightIndices[key] || [];
                    const colorHex = HIGHLIGHT_PALETTE[key] !== undefined ? HIGHLIGHT_PALETTE[key] : 0xffffff;
                    addHighlightSpheres(indices, colorHex);
                });
            }
        }

        function createInstanceLabels(instancesData) {
            if (!instancesData || instancesData.length === 0) return;
            
            // Get positions from ground truth point cloud
            const positions = pointClouds[1].geometry.attributes.position;
            
            // Create labels and bounding boxes for ground truth panel (scene 1)
            instancesData.forEach(instance => {
                // Calculate bounding box for this instance
                const indices = instance.indices;
                let minX = Infinity, minY = Infinity, minZ = Infinity;
                let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
                
                indices.forEach(idx => {
                    const x = positions.getX(idx);
                    const y = positions.getY(idx);
                    const z = positions.getZ(idx);
                    minX = Math.min(minX, x);
                    minY = Math.min(minY, y);
                    minZ = Math.min(minZ, z);
                    maxX = Math.max(maxX, x);
                    maxY = Math.max(maxY, y);
                    maxZ = Math.max(maxZ, z);
                });
                
                // Create bounding box
                const width = maxX - minX;
                const height = maxY - minY;
                const depth = maxZ - minZ;
                const centerX = (minX + maxX) / 2;
                const centerY = (minY + maxY) / 2;
                const centerZ = (minZ + maxZ) / 2;
                
                // Create box geometry (wireframe)
                const boxGeometry = new THREE.BoxGeometry(width, height, depth);
                const boxEdges = new THREE.EdgesGeometry(boxGeometry);
                const boxMaterial = new THREE.LineBasicMaterial({ 
                    color: 0xff0000, 
                    linewidth: 2 
                });
                const boxLines = new THREE.LineSegments(boxEdges, boxMaterial);
                boxLines.position.set(centerX, centerY, centerZ);
                
                // Add to ground truth point cloud
                pointClouds[1].add(boxLines);
                instanceLabels.push(boxLines);
                
                // Create canvas for text label
                const canvas = document.createElement('canvas');
                const context = canvas.getContext('2d');
                canvas.width = 256;
                canvas.height = 64;
                
                // Draw background with border
                context.fillStyle = 'rgba(255, 255, 255, 0.95)';
                context.fillRect(0, 0, canvas.width, canvas.height);
                
                // Draw black border
                context.strokeStyle = 'black';
                context.lineWidth = 3;
                context.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
                
                // Draw text
                context.fillStyle = 'black';
                context.font = 'bold 24px Arial';
                context.textAlign = 'center';
                context.textBaseline = 'middle';
                context.fillText(instance.text, canvas.width / 2, canvas.height / 2);
                
                // Create texture and sprite
                const texture = new THREE.CanvasTexture(canvas);
                const spriteMaterial = new THREE.SpriteMaterial({ 
                    map: texture,
                    depthTest: false,  // Render on top of everything
                    depthWrite: false
                });
                const sprite = new THREE.Sprite(spriteMaterial);
                
                // Position label at centroid
                sprite.position.set(
                    instance.centroid[0],
                    instance.centroid[1],
                    instance.centroid[2]
                );
                sprite.scale.set(0.5, 0.125, 1);
                sprite.renderOrder = 999;
                
                // Add sprite to ground truth point cloud
                pointClouds[1].add(sprite);
                instanceLabels.push(sprite);
            });
        }

        function updateUI() {
            document.getElementById('count').textContent = selectedIndices.length;
        }

        function clearSelection() {
            if (!pointClouds[0]) return;
            
            // Remove all sphere markers
            while (selectedPointsGroup.children.length > 0) {
                selectedPointsGroup.remove(selectedPointsGroup.children[0]);
            }
            
            selectedIndices = [];
            updateUI();
        }

        function submitSelection() {
            document.getElementById('submit').disabled = true;
            document.getElementById('status').textContent = 'Submitting selection...';
            
            fetch('/submit_selection', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ selected_indices: selectedIndices })
            })
            .then(r => r.json())
            .then(data => {
                document.getElementById('status').textContent = 'Selection submitted. Waiting...';
                document.getElementById('hint').textContent = 'Waiting for next iteration...';
                isWaitingForData = true;
                selectedIndices = [];
                pointClouds.forEach((pc, i) => {
                    if (pc) scenes[i].remove(pc);
                });
                pointClouds = [];
                if (selectedPointsGroup) {
                    scenes[0].remove(selectedPointsGroup);
                    selectedPointsGroup = null;
                }
                if (highlightPointsGroup) {
                    scenes[5].remove(highlightPointsGroup);
                    highlightPointsGroup = null;
                }
                syncRotation = { x: 0, y: 0 };
                syncPosition = { x: 0, y: 0 };
                pollForData();
            });
        }

        init();
    </script>
</body>
</html>
'''

# Global state for communication between training script and web interface
class VisualizationState:
    def __init__(self):
        self.data_queue = Queue()
        self.result_queue = Queue()
        self.current_data = None
        self.is_waiting = False
        
state = VisualizationState()

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/get_data')
def get_data():
    """Frontend polls this to get new point cloud data"""
    try:
        if state.current_data is not None:
            return jsonify({
                'ready': True,
                'point_clouds': state.current_data['point_clouds'],
                'instances': state.current_data.get('instances', []),
                'legend': state.current_data.get('legend', []),
                'highlight_indices': state.current_data.get('highlight_indices', []),
                'hint': state.current_data['hint'],
                'iteration': state.current_data['iteration'],
                'num_points': len(state.current_data['point_clouds'][0]['positions'])
            })
        else:
            return jsonify({'ready': False})
    except Exception as e:
        print(f"Error in /get_data: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/submit_selection', methods=['POST'])
def submit_selection():
    """Frontend submits selected indices here"""
    from flask import request
    data = request.json
    selected_indices = data['selected_indices']
    
    # Put result in queue for training script to retrieve
    state.result_queue.put(selected_indices)
    state.current_data = None
    state.is_waiting = False
    
    return jsonify({'status': 'success'})

def start_server(port=9997):
    """Start Flask server in background thread"""
    app.run(host='0.0.0.0', port=port, debug=False, use_reloader=False)

# API for training script
class WebVisualizer:
    """
    Drop-in replacement for Open3D's VisualizerWithEditing
    Usage in training script:
    
        vis = WebVisualizer()
        vis.create_window(window_name="Select negative samples")
        vis.add_geometry(pcd, ground_truth, entropy_map, error_map)
        vis.run()
        picked_idx = vis.get_picked_points()
    """
    
    def __init__(self, port=9997):
        self.pcds = []
        self.hint = ""
        self.iteration = 0
        self.server_port = port
        self.server_thread = None
        self.server_started = False
        self.legend = []
        self.index_mapping = None  # Mapping from filtered indices to original indices
        self.instances = []
        self.invalid_mask = None
        self.highlight_indices = []
        
    def create_window(self, window_name="Point Cloud Viewer"):
        """Initialize the window"""
        self.hint = window_name
        
        # Start server if not already running
        if not self.server_started:
            self.server_thread = threading.Thread(target=partial(start_server, port=self.server_port), daemon=True)
            self.server_thread.start()
            self.server_started = True
            time.sleep(2)  # Give server time to start
            print(f"Web interface started at http://localhost:{self.server_port}")
            print(f"Open this URL in your browser to interact")
        
    def add_geometry(self, pcd, ground_truth=None, entropy_map=None, error_map=None,
                     original_point_cloud=None, feature_map=None, stabilization_map=None,
                     extra_map=None, legend=None, instances=None, highlight_indices=None,
                     invalid_mask=None):
        """
        Add point cloud geometries
        Args:
            pcd: Main prediction point cloud (user can click on this)
            ground_truth: Ground truth point cloud (reference only)
            entropy_map: Entropy map point cloud (reference only)
            error_map: Error map point cloud (reference only)
            original_point_cloud: Original point cloud (reference only)
            feature_map: Feature map point cloud (reference only)
            legend: List of (label, color) tuples, e.g. [('class1', [0, 0, 1]), ('class2', [0.7, 0.2, 0])]
            instances: List of (mask, text) tuples for highlighting instances in ground truth panel
                      mask: 0-1 numpy array with shape (N,)
                      text: label text to display
            highlight_indices: List of point indices, or dict of groups -> indices, to highlight in the prediction panel
            invalid_mask: Boolean numpy array with shape (N,) where True means invalid point to hide
        """
        self.pcds = [
            pcd,
            ground_truth,
            entropy_map,
            error_map,
            original_point_cloud,
            feature_map,
            stabilization_map,
            extra_map,
        ]
        self.legend = legend if legend is not None else []
        self.instances = instances if instances is not None else []
        self.highlight_indices = highlight_indices if highlight_indices is not None else []
        self.invalid_mask = invalid_mask
        
    def run(self):
        """
        Display point clouds and wait for user interaction
        Blocks until user submits selection
        """
        if not self.pcds or self.pcds[0] is None:
            raise ValueError("No point cloud added. Call add_geometry() first.")
        
        # Calculate normalization parameters from the main point cloud
        main_points = np.asarray(self.pcds[0].points)
        center = main_points.mean(axis=0)
        max_dist = np.abs(main_points - center).max()
        scale = 2.0 / max_dist if max_dist > 0 else 1.0
        main_points_norm = (main_points - center) * scale
        
        print(f"Normalizing point clouds: center={center}, scale={scale}")
        
        # Prepare data for web interface
        point_clouds_data = []
        instances_data = []
        
        # Determine which points are valid
        if self.invalid_mask is not None:
            valid_mask = ~self.invalid_mask
        else:
            # If no mask provided, all points are valid
            valid_mask = np.ones(len(np.asarray(self.pcds[0].points)), dtype=bool)
        
        # Store mapping from filtered indices to original indices
        self.index_mapping = np.where(valid_mask)[0]
        highlight_indices_filtered = [] if not isinstance(self.highlight_indices, dict) else {}
        if self.highlight_indices:
            inv_mapping = -np.ones(valid_mask.shape[0], dtype=int)
            inv_mapping[self.index_mapping] = np.arange(len(self.index_mapping))

            if isinstance(self.highlight_indices, dict):
                for key, indices in self.highlight_indices.items():
                    if indices is None or len(indices) == 0:
                        continue
                    arr = np.array(indices, dtype=int)
                    arr = arr[(arr >= 0) & (arr < len(valid_mask))]
                    if arr.size == 0:
                        continue
                    mapped = inv_mapping[arr]
                    mapped = mapped[mapped >= 0].tolist()
                    if mapped:
                        highlight_indices_filtered[key] = mapped
            else:
                highlight_indices = np.array(self.highlight_indices, dtype=int)
                highlight_indices = highlight_indices[
                    (highlight_indices >= 0) & (highlight_indices < len(valid_mask))
                ]
                if highlight_indices.size > 0:
                    mapped = inv_mapping[highlight_indices]
                    highlight_indices_filtered = mapped[mapped >= 0].tolist()
        
        for idx, pcd in enumerate(self.pcds):
            if pcd is None:
                # Keep panel visually empty while preserving point count
                points = main_points_norm[valid_mask]
                colors = np.ones((len(points), 3))
            else:
                points = np.asarray(pcd.points)
                
                # Normalize points to fit in [-2, 2] range centered at origin
                points = (points - center) * scale
                
                if pcd.has_colors():
                    colors = np.asarray(pcd.colors)
                    # Ensure colors are in [0, 1] range
                    if colors.max() > 1.0:
                        colors = colors / 255.0
                else:
                    colors = np.ones((len(points), 3)) * 0.5
                
                # Apply valid mask to filter points for all panels
                points = points[valid_mask]
                colors = colors[valid_mask]
                # print(f"Point cloud {idx}: Filtered out {(~valid_mask).sum()} invalid points, {len(points)} points remaining")
                
                # Process instances for ground truth panel (idx == 1)
                if idx == 1 and self.instances:
                    for mask, text in self.instances:
                        # Apply filtering to get instance indices in filtered space
                        mask_filtered = mask[valid_mask]
                        instance_indices = np.where(mask_filtered > 0)[0]
                        
                        if len(instance_indices) > 0:
                            # Calculate centroid from ORIGINAL (unfiltered) points
                            # This ensures the label stays at the true center of the instance
                            original_points = np.asarray(pcd.points)
                            original_instance_points = original_points[mask > 0]
                            
                            # Normalize the centroid the same way as the points
                            centroid = original_instance_points.mean(axis=0)
                            centroid = (centroid - center) * scale
                            
                            instances_data.append({
                                'indices': instance_indices.tolist(),
                                'text': text,
                                'centroid': centroid.tolist()
                            })
            
            point_clouds_data.append({
                'positions': points.tolist(),
                'colors': colors.tolist()
            })
        
        # Send data to web interface
        state.current_data = {
            'point_clouds': point_clouds_data,
            'instances': instances_data,
            'legend': self.legend,
            'highlight_indices': highlight_indices_filtered,
            'hint': self.hint,
            'iteration': self.iteration
        }
        state.is_waiting = True
        
        print(f"\n{'='*60}")
        print(f"Waiting for user input at http://localhost:{self.server_port}")
        print(f"Hint: {self.hint}")
        print(f"{'='*60}\n")
        
        # Block and wait for user to submit selection
        picked_indices = state.result_queue.get()
        
        # Convert filtered indices back to original indices
        if self.index_mapping is not None and len(picked_indices) > 0:
            original_indices = [self.index_mapping[i] for i in picked_indices]
            print(f"Converted filtered indices {picked_indices} to original indices {original_indices}")
            picked_indices = original_indices
        
        self.picked_indices = picked_indices
        self.iteration += 1
        
        return picked_indices
        
    def destroy_window(self):
        """Clean up (no-op for web interface)"""
        pass
    
    def get_picked_points(self):
        """Get the indices of picked points"""
        return self.picked_indices


visualizer_web = None

def vis_web(pc_np, hint='default', max_label=None, max_value=None, heat_map=False, Flag=True, port=9997):
    if Flag==False:
        return 0
    if type(pc_np) is not np.ndarray:
        pc_np = pc_np.cpu().data.numpy()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc_np[:, :3])
    if pc_np.shape[-1] == 4:
        labels = pc_np[:, -1]
        max_label = max_label if max_label is not None else labels.max()
        min_label = labels.min()
        if np.unique(labels).shape[0] == 2:
            color_1, color_2 = np.unique(labels)
            colors = np.zeros((pc_np.shape[0],3))
            colors[np.where(labels == color_1)[0]] = [0, 0, 1]
            colors[np.where(labels == color_2)[0]] = [1, 0, 0]

        elif np.unique(labels).shape[0] == 3 and labels.min()==-1:
            _, color_1, color_2 = np.unique(labels)
            colors = np.zeros((pc_np.shape[0],3))
            colors[np.where(labels == color_1)[0]] = [0, 0, 1]
            colors[np.where(labels == color_2)[0]] = [1, 0, 0]
            colors[np.where(labels == -1)[0]] = [0,0,0]

        elif heat_map:
            if max_value is not None:
                max_label = max_value
            colors = plt.get_cmap("gist_heat")(labels / max_label)[:,:3]
            if labels.min()==-1:
                colors[np.where(labels==-1)[0]] = [0,0,0]
        else:
            if min_label >= 0:
                colors = plt.get_cmap("tab20")((labels-min_label) / (max_label-min_label))[:, :3]
            if min_label == -1:
                idx = np.where(labels == -1)[0]
                colors = plt.get_cmap("tab20")((labels-min_label) / (max_label-min_label))[:, :3]
                colors[idx] = [0, 0, 0]

        pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
    elif pc_np.shape[-1] == 6:
        colors = pc_np[:,3:]
        if colors.max() > 1:
            colors = colors / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    global visualizer_web
    if visualizer_web is None:
        visualizer_web = WebVisualizer(port)
    visualizer_web.create_window(window_name=hint)
    visualizer_web.add_geometry(pcd)
    visualizer_web.run()


def vis_and_interact_web(pc_np, hint=None, Flag=True, max_value=None, max_label=None, port=9997):
    if Flag==False:
        return []
    if type(pc_np) is not np.ndarray:
        pc_np = pc_np.cpu().data.numpy()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc_np[:,:3])
    if pc_np.shape[-1] == 4:
        labels = pc_np[:, -1]
        max_label = max_label if max_label is not None else labels.max()
        min_label = labels.min()
        if np.unique(labels).shape[0] == 2:
            color_1, color_2 = np.unique(labels)
            colors = np.zeros((pc_np.shape[0], 3))
            colors[np.where(labels == color_1)[0]] = [0, 0, 1]
            colors[np.where(labels == color_2)[0]] = [1, 0, 0]
        elif (labels % 1).sum() == 0:
            if min_label >= 0:
                colors = plt.get_cmap("tab20")((labels-min_label) / (max_label-min_label))[:, :3]
            if min_label == -1:
                idx = np.where(labels == -1)[0]
                colors = plt.get_cmap("tab20")((labels-min_label) / (max_label-min_label))[:, :3]
                colors[idx] = [0, 0, 0]
        else:
            if max_value is not None:
                max_label = max_value
            colors = plt.get_cmap("gist_heat")(labels / max_label)[:, :3]
        pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
    elif pc_np.shape[-1] == 6:
        colors = pc_np[:, 3:]
        if colors.max() > 1:
            colors = colors / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    global visualizer_web
    if visualizer_web is None:
        visualizer_web = WebVisualizer(port)
    visualizer_web.create_window(window_name=hint)
    visualizer_web.add_geometry(pcd)
    visualizer_web.run()
    picked_idx = visualizer_web.get_picked_points()
    return picked_idx

def vis_and_interact_web_all(pcd, label, entropy, err_map, original_pcd, feature_pcd,
                             stabilization_pcd=None, extra_pcd=None, legend=None, instances=None,
                             highlight_indices=None, invalid_mask=None, port=9997):
    global visualizer_web
    if visualizer_web is None:
        visualizer_web = WebVisualizer(port)
    visualizer_web.create_window()
    visualizer_web.add_geometry(
        pcd,
        label,
        entropy,
        err_map,
        original_pcd,
        feature_pcd,
        stabilization_pcd,
        extra_pcd,
        legend=legend,
        instances=instances,
        highlight_indices=highlight_indices,
        invalid_mask=invalid_mask,
    )
    visualizer_web.run()
    picked_idx = visualizer_web.get_picked_points()
    return picked_idx

def process_vis_pcd(
    point,
    feat,
    color_map=None,
    use_original_color=False,
    use_color_map=False,
    error_map=False,
    heat_map=False,
    plt_cmap="gist_heat",
):
    if isinstance(feat, torch.Tensor):
        feat = feat.detach().cpu().numpy()
    if isinstance(point, torch.Tensor):
        point = point.detach().cpu().numpy()

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(point)

    if feat.shape[0] > 0:
        if len(feat.shape) == 1 or feat.shape[1] == 1:
            # [-1, n_cls - 1] label or [0, 1] heatmap
            labels = feat.reshape(-1)

            if heat_map:
                # [0, 1] heatmap
                # Colormap discards negative values
                color = plt.get_cmap(plt_cmap)(labels / labels.max())[:, :3]

            elif color_map is not None and use_color_map:
                # [-1, n_cls - 1] label with color map
                color_np = np.concatenate(list(color_map.values())).reshape(-1, 3)
                color = color_np[labels].reshape((-1, 3))
                color[labels == -1] = [0, 0, 0]  # invalid_idx

            elif error_map:
                # [-1, 0, 1] label for error map
                color = np.zeros((labels.shape[0], 3))
                color[labels == 0] = [0, 0, 1]
                color[labels == 1] = [1, 0, 0]

            else:
                # [-1, n_cls - 1] label with plt Colormap
                # Colormap discards -1 values
                color = plt.get_cmap("tab20")(labels / labels.max())[:, :3]
                color[labels == -1] = [0, 0, 0]  # invalid_idx

            pcd.colors = o3d.utility.Vector3dVector(color)

        elif feat.shape[1] == 3 and use_original_color:
            # use original color
            color = feat.reshape((-1, 3))
            if color.max() > 1:
                color = color / 255.0
            pcd.colors = o3d.utility.Vector3dVector(color)

        else:
            raise AssertionError("Unsupported feature shape for visualization.")
    return pcd


def visualize_and_interact(
    point,
    color,
    label,
    pred_origin,
    pred_transformed,
    class_names,
    port=9997
):
    if isinstance(point, torch.Tensor):
        point = point.detach().cpu().numpy()
    if isinstance(color, torch.Tensor):
        color = color.detach().cpu().numpy()
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()
    if isinstance(pred_origin, torch.Tensor):
        pred_origin = pred_origin.detach().cpu().numpy()
    if isinstance(pred_transformed, torch.Tensor):
        pred_transformed = pred_transformed.detach().cpu().numpy()

    n_classes = max(len(class_names), pred_origin.max() + 1)
    colormap = plt.get_cmap("gist_rainbow")(np.linspace(0, 1, n_classes))[:, :3]
    colormap = {i: colormap[i] for i in range(colormap.shape[0])}
    # gt visualization
    gt_pcd = process_vis_pcd(point, label.reshape(-1, 1), color_map=colormap, use_color_map=True)

    # prediction visualization
    pred_origin_pcd = process_vis_pcd(point, pred_origin.reshape(-1, 1), color_map=colormap, use_color_map=True)
    pred_transformed_pcd = process_vis_pcd(point, pred_transformed.reshape(-1, 1), color_map=colormap, use_color_map=True)
    
    error_map = 1.0 * (pred_transformed != label)
    error_map_pcd = process_vis_pcd(point, error_map.reshape(-1, 1), error_map=True)

    # original color visualization
    original_pcd = process_vis_pcd(point, color, use_original_color=True)

    # legend
    # label_set = np.unique(np.concatenate([pred_transformed.flatten(), label.flatten()]))
    label_set = np.arange(len(class_names))
    legend_list = [
        (class_names[l], list(colormap[l]))
        for l in label_set
        if l != -1
    ]

    picked_idx = vis_and_interact_web_all(
        pred_transformed_pcd,
        gt_pcd,
        pred_origin_pcd,
        error_map_pcd,
        original_pcd,
        None,
        None,
        None,
        legend=legend_list,
        instances=None,
        highlight_indices=None,
        invalid_mask=None,
        port=port,
    )

    return picked_idx