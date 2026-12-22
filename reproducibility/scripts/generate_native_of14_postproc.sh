#!/usr/bin/env bash
set -u
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

OUT="/mnt/c/AI-Native/workspaces/P8_CAREER_PORTFOLIO_HUB/sciverify_full_q1_ssot/experiments_v040/openfoam14_native_postproc"
WORK="/tmp/sciverify_v040_native_of14"
rm -rf "$WORK" "$OUT"
mkdir -p "$WORK" "$OUT"

set +u
source /opt/openfoam14/etc/bashrc
set -u

# Part A: 3-grid lid-driven cavity with native OpenFOAM 14 volFieldValue postProcessing/
for N in 10 20 40; do
  cdir="$WORK/cavity_${N}"
  mkdir -p "$cdir"/{0,constant,system}
  cat > "$cdir/system/blockMeshDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }
scale 0.1;
vertices (
  (0 0 0) (1 0 0) (1 1 0) (0 1 0)
  (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1)
);
blocks ( hex (0 1 2 3 4 5 6 7) (${N} ${N} 1) simpleGrading (1 1 1) );
edges ();
boundary (
  movingWall { type wall; faces ( (3 7 6 2) ); }
  fixedWalls { type wall; faces ( (0 4 7 3) (2 6 5 1) (1 5 4 0) ); }
  frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
mergePatchPairs ();
EOF

  cat > "$cdir/system/controlDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
solver          incompressibleFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.5;
deltaT          0.002;
writeControl    runTime;
writeInterval   0.5;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
functions
{
    magU
    {
        type            mag;
        libs            ("libfieldFunctionObjects.so");
        field           U;
        writeControl    none;
    }
    volMeanMagU
    {
        type            volFieldValue;
        libs            ("libfieldFunctionObjects.so");
        writeControl    timeStep;
        writeInterval   50;
        writeFields     false;
        operation       volAverage;
        cellZone        all;
        fields          (mag(U));
    }
    volMaxU
    {
        type            volFieldValue;
        libs            ("libfieldFunctionObjects.so");
        writeControl    timeStep;
        writeInterval   50;
        writeFields     false;
        operation       maxMag;
        cellZone        all;
        fields          (U);
    }
}
EOF

  cat > "$cdir/system/fvSchemes" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; grad(p) Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; }
laplacianSchemes { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes { default orthogonal; }
EOF

  cat > "$cdir/system/fvSolution" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers {
  p { solver PCG; preconditioner DIC; tolerance 1e-07; relTol 0.01; maxIter 1000; }
  pFinal { \$p; relTol 0; }
  U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-07; relTol 0; maxIter 1000; }
}
PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
EOF

  cat > "$cdir/constant/physicalProperties" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object physicalProperties; }
viscosityModel constant;
nu [0 2 -1 0 0 0 0] 0.01;
EOF
  cp "$cdir/constant/physicalProperties" "$cdir/constant/transportProperties"

  cat > "$cdir/0/p" <<EOF
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {
  movingWall { type zeroGradient; }
  fixedWalls { type zeroGradient; }
  frontAndBack { type empty; }
}
EOF

  cat > "$cdir/0/U" <<EOF
FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField {
  movingWall { type fixedValue; value uniform (1 0 0); }
  fixedWalls { type noSlip; }
  frontAndBack { type empty; }
}
EOF

  (cd "$cdir" && blockMesh > "$OUT/cavity_${N}_blockMesh.log" 2>&1 && icoFoam > "$OUT/cavity_${N}_icoFoam.log" 2>&1) || true
  if [ -f "$cdir/postProcessing/volMeanMagU/0/volFieldValue.dat" ]; then
    cp "$cdir/postProcessing/volMeanMagU/0/volFieldValue.dat" "$OUT/cavity_${N}_volMeanU.dat"
  fi
  if [ -f "$cdir/postProcessing/volMaxU/0/volFieldValue.dat" ]; then
    cp "$cdir/postProcessing/volMaxU/0/volFieldValue.dat" "$OUT/cavity_${N}_volMaxU.dat"
  fi
done

# Part B: Steady 2D laminar channel with native surfaceFieldValue inlet/outlet phi flux files
ch="$WORK/channel_20"
mkdir -p "$ch"/{0,constant,system}
cat > "$ch/system/blockMeshDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }
scale 0.1;
vertices (
  (0 0 0) (4 0 0) (4 1 0) (0 1 0)
  (0 0 0.1) (4 0 0.1) (4 1 0.1) (0 1 0.1)
);
blocks ( hex (0 1 2 3 4 5 6 7) (40 20 1) simpleGrading (1 1 1) );
edges ();
boundary (
  inlet { type patch; faces ( (0 4 7 3) ); }
  outlet { type patch; faces ( (2 6 5 1) ); }
  walls { type wall; faces ( (3 7 6 2) (1 5 4 0) ); }
  frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
mergePatchPairs ();
EOF
cat > "$ch/system/controlDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
solver          incompressibleFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.8;
deltaT          0.002;
writeControl    runTime;
writeInterval   0.8;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
functions
{
    inletFlux
    {
        type            surfaceFieldValue;
        libs            ("libfieldFunctionObjects.so");
        writeControl    timeStep;
        writeInterval   100;
        writeFields     false;
        operation       sum;
        patch           inlet;
        fields          (phi);
    }
    outletFlux
    {
        type            surfaceFieldValue;
        libs            ("libfieldFunctionObjects.so");
        writeControl    timeStep;
        writeInterval   100;
        writeFields     false;
        operation       sum;
        patch           outlet;
        fields          (phi);
    }
}
EOF
cat > "$ch/system/fvSchemes" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; grad(p) Gauss linear; }
divSchemes { default none; div(phi,U) Gauss upwind; }
laplacianSchemes { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes { default orthogonal; }
EOF
cat > "$ch/system/fvSolution" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers {
  p { solver PCG; preconditioner DIC; tolerance 1e-07; relTol 0.01; maxIter 1000; }
  pFinal { \$p; relTol 0; }
  U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-07; relTol 0; maxIter 1000; }
}
PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; }
EOF
cat > "$ch/constant/physicalProperties" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object physicalProperties; }
viscosityModel constant;
nu [0 2 -1 0 0 0 0] 0.01;
EOF
cp "$ch/constant/physicalProperties" "$ch/constant/transportProperties"
cat > "$ch/0/p" <<EOF
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {
  inlet { type zeroGradient; }
  outlet { type fixedValue; value uniform 0; }
  walls { type zeroGradient; }
  frontAndBack { type empty; }
}
EOF
cat > "$ch/0/U" <<EOF
FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField {
  inlet { type fixedValue; value uniform (0.5 0 0); }
  outlet { type zeroGradient; }
  walls { type noSlip; }
  frontAndBack { type empty; }
}
EOF
(cd "$ch" && blockMesh > "$OUT/channel_blockMesh.log" 2>&1 && icoFoam > "$OUT/channel_icoFoam.log" 2>&1) || true
[ -f "$ch/postProcessing/inletFlux/0/surfaceFieldValue.dat" ] && cp "$ch/postProcessing/inletFlux/0/surfaceFieldValue.dat" "$OUT/channel_inletFlux.dat"
[ -f "$ch/postProcessing/outletFlux/0/surfaceFieldValue.dat" ] && cp "$ch/postProcessing/outletFlux/0/surfaceFieldValue.dat" "$OUT/channel_outletFlux.dat"

ls -la "$OUT"
rm -rf "$WORK"
echo "NATIVE_OF14_POSTPROC_DONE"
