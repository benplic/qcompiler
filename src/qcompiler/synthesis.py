import numpy as np
from .ir import CircuitIR, GateOp
from .hardware import HardwareTarget

H_MATRIX = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)

def _rz_matrix(angle: float) -> np.ndarray:
    return np.array([[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]], dtype=complex)

def decompose_2qubit_gate(op: GateOp, target: HardwareTarget) -> list[GateOp]:
    """Decompose a 2-qubit gate into native gates."""
    p0, p1 = op.qubits

    if op.name == "swap":
        cx_list = [
            GateOp(name="cx", qubits=(p0, p1)),
            GateOp(name="cx", qubits=(p1, p0)),
            GateOp(name="cx", qubits=(p0, p1)),
        ]
    elif op.name == "cz":
        if 'cz' in target.native_2q_gates:
            return [op]
        return [
            GateOp(name="h", qubits=(p1,), matrix=H_MATRIX),
            GateOp(name="cx", qubits=(p0, p1)),
            GateOp(name="h", qubits=(p1,), matrix=H_MATRIX),
        ]
    elif op.name == "cp":
        lam = op.params[0]
        cx_list = [
            GateOp(name="rz", qubits=(p0,), params=(lam / 2.0,), matrix=_rz_matrix(lam / 2.0)),
            GateOp(name="cx", qubits=(p0, p1)),
            GateOp(name="rz", qubits=(p1,), params=(-lam / 2.0,), matrix=_rz_matrix(-lam / 2.0)),
            GateOp(name="cx", qubits=(p0, p1)),
            GateOp(name="rz", qubits=(p1,), params=(lam / 2.0,), matrix=_rz_matrix(lam / 2.0)),
        ]
    elif op.name == "cx":
        cx_list = [op]
    else:
        raise ValueError(f"Unsupported 2-qubit gate '{op.name}'.")

    if 'cx' in target.native_2q_gates:
        return cx_list

    native_ops: list[GateOp] = []
    for cx_op in cx_list:
        if cx_op.name == "cx":
            c, t = cx_op.qubits
            native_ops.append(GateOp(name="h", qubits=(t,), matrix=H_MATRIX))
            native_ops.append(GateOp(name="cz", qubits=(c, t)))
            native_ops.append(GateOp(name="h", qubits=(t,), matrix=H_MATRIX))
        else:
            native_ops.append(cx_op)
    return native_ops

def synthesize_1q(unitary: np.ndarray, qubit: int, tol: float = 1e-9) -> list[GateOp]:
    """Synthesize a 1-qubit unitary into native gates."""
    # Normalize U into SU(2) so det(U_su2) == 1
    det = np.linalg.det(unitary)
    u_su2 = unitary / np.sqrt(det)

    # Extract Z-X-Z Euler angles: U_su2 = Rz(phi) @ Rx(theta) @ Rz(lam)
    # arctan2 avoids arccos precision loss near theta = 0 and theta = pi
    theta = 2.0 * np.arctan2(np.abs(u_su2[1, 0]), np.abs(u_su2[0, 0]))
    phi_plus_lam = 2.0 * np.angle(u_su2[1, 1]) if np.cos(theta / 2.0) > tol else 0.0
    phi_minus_lam = 2.0 * np.angle(1j * u_su2[1, 0]) if np.sin(theta / 2.0) > tol else 0.0
    phi = 0.5 * (phi_plus_lam + phi_minus_lam)
    lam = 0.5 * (phi_plus_lam - phi_minus_lam)

    def _wrap(angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    # Fast path 1: pure Z rotation (0 physical pulses)
    if theta <= tol:
        wrapped = _wrap(phi + lam)
        return [GateOp("rz", (qubit,), params=(wrapped,))] if abs(wrapped) > tol else []

    # Fast path 2: native X + optional virtual Rz (1 physical pulse instead of 2 SX)
    # Since Rz(alpha) @ X == i * [[0, -i e^{-i alpha/2}], [-i e^{i alpha/2}, 0]],
    # circuit time order is X first, then Rz(phi - lam).
    if abs(np.pi - theta) <= tol:
        ops: list[GateOp] = [GateOp("x", (qubit,))]
        wrapped = _wrap(phi_minus_lam)
        if abs(wrapped) > tol:
            ops.append(GateOp("rz", (qubit,), params=(wrapped,)))
        return ops

    # Optional fast path 3: single-SX family (H, SX, Sxdg, Ry(±pi/2), Rz·H·Rz)
    # Circuit order for Rz(phi) @ Rx(pi/2) @ Rz(lam) is lam, SX, phi
    if abs(np.pi / 2.0 - theta) <= tol:
        ops: list[GateOp] = []
        for name, angle in (("rz", lam), ("sx", None), ("rz", phi)):
            if name == "rz" and angle is not None:
                wrapped = _wrap(angle)
                if abs(wrapped) > tol:
                    ops.append(GateOp("rz", (qubit,), params=(wrapped,)))
            else:
                ops.append(GateOp("sx", (qubit,)))
        return ops

    # Map Rz(phi) · Rx(theta) · Rz(lam) -> Rz(phi - pi/2) · SX · Rz(pi - theta) · SX · Rz(lam - pi/2)
    # Reordered to left-to-right circuit execution order (lam first, phi last)
    raw_sequence = [
        ("rz", lam - np.pi / 2.0),
        ("sx", None),
        ("rz", np.pi - theta),
        ("sx", None),
        ("rz", phi - np.pi / 2.0),
    ]

    ops: list[GateOp] = []
    for name, angle in raw_sequence:
        if name == "rz" and angle is not None:
            # Wrap angle into (-pi, pi] and skip near-zero rotations
            wrapped = _wrap(angle)
            if abs(wrapped) > tol:
                ops.append(GateOp("rz", (qubit,), params=(wrapped,)))
        else:
            ops.append(GateOp("sx", (qubit,)))
    return ops

def synthesize_circuit(ir: CircuitIR, target: HardwareTarget, tol: float = 1e-9) -> CircuitIR:
    """Translate routed CircuitIR into native gates with 1Q fusion."""
    pending_1q: dict[int, np.ndarray] = {q: np.eye(2, dtype=complex) for q in range(ir.num_qubits)}
    synthesized_ops: list[GateOp] = []

    def flush_wire(q: int) -> None:
        unitary = pending_1q[q]
        u_su2 = unitary / np.sqrt(np.linalg.det(unitary))
        eye = np.eye(2, dtype=complex)
        if not (np.allclose(u_su2, eye, atol=tol) or np.allclose(u_su2, -eye, atol=tol)):
            synthesized_ops.extend(synthesize_1q(unitary, q, tol=tol))
        pending_1q[q] = np.eye(2, dtype=complex)

    for op in ir.ops:
        expanded_ops = decompose_2qubit_gate(op, target) if op.is_two_qubit_gate else [op]

        for sub_op in expanded_ops:
            if not sub_op.is_two_qubit_gate:
                if sub_op.matrix is None:
                    raise ValueError(f"1Q GateOp '{sub_op.name}' is missing its matrix.")
                q = sub_op.qubits[0]
                pending_1q[q] = sub_op.matrix @ pending_1q[q]
            else:
                p0, p1 = sub_op.qubits
                flush_wire(p0)
                flush_wire(p1)
                synthesized_ops.append(GateOp(name=sub_op.name, qubits=(p0, p1), params=sub_op.params))

    for q in range(ir.num_qubits):
        flush_wire(q)

    return CircuitIR(
        num_qubits=ir.num_qubits,
        ops=synthesized_ops,
        initial_layout=ir.initial_layout.copy() if ir.initial_layout else None,
        final_layout=ir.final_layout.copy() if ir.final_layout else None,
    )
