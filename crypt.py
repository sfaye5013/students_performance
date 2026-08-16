"""
Chiffrement homomorphe (CKKS) des données envoyées au modèle — via TenSEAL.
https://github.com/OpenMined/TenSEAL

Principe :
1. Le client (app.py) chiffre ses valeurs avec `Crypt.encrypt`. Le vecteur
   chiffré obtenu est lié à un contexte PUBLIC (sans clé secrète) : quiconque
   le reçoit peut calculer dessus mais ne peut jamais le déchiffrer.
2. Le "modèle" reçoit ce vecteur chiffré, effectue ses calculs (addition,
   multiplication par des constantes en clair, produit scalaire) directement
   dessus et renvoie un nouveau vecteur chiffré, sans jamais voir les valeurs
   en clair.
3. Seul le client, détenteur de la clé secrète, peut déchiffrer le résultat
   avec `Crypt.decrypt`.
"""

from __future__ import annotations

import tenseal as ts


class Crypt:
    """Gère le contexte CKKS (génération des clés, chiffrement, déchiffrement)."""

    def __init__(
        self,
        poly_modulus_degree: int = 8192,
        coeff_mod_bit_sizes: list[int] | None = None,
        global_scale: float = 2 ** 40,
    ):
        if coeff_mod_bit_sizes is None:
            coeff_mod_bit_sizes = [60, 40, 40, 60]

        self._context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes,
        )
        self._context.generate_galois_keys()
        self._context.global_scale = global_scale

        # Clé secrète conservée côté client uniquement, et contexte public
        # (sans clé secrète) qui sera lié aux données envoyées au modèle.
        self._secret_key = self._context.secret_key()
        self._public_context_bytes = self._context.serialize(save_secret_key=False)

    def encrypt(self, values) -> ts.CKKSVector:
        """
        Chiffre un vecteur de valeurs en clair (list/np.ndarray) et retourne
        un vecteur chiffré lié à un contexte PUBLIC : celui-ci peut être
        transmis au modèle en toute sécurité, sans lui donner la possibilité
        de le déchiffrer.
        """
        enc_values = ts.ckks_vector(self._context, list(values))
        public_context = ts.context_from(self._public_context_bytes)
        return ts.ckks_vector_from(public_context, enc_values.serialize())

    def decrypt(self, enc_values: ts.CKKSVector) -> list[float]:
        """Déchiffre un vecteur chiffré à l'aide de la clé secrète du client."""
        return enc_values.decrypt(self._secret_key)

    def to_bytes(self, enc_values: ts.CKKSVector) -> bytes:
        """Sérialise un vecteur chiffré (à transmettre, stocker, coller ailleurs...)."""
        return enc_values.serialize()

    def from_bytes(self, data: bytes) -> ts.CKKSVector:
        """
        Reconstruit un vecteur chiffré à partir de ses octets sérialisés
        (ex. reçus du client), lié au contexte PUBLIC : permet de calculer
        dessus sans jamais pouvoir le déchiffrer.
        """
        public_context = ts.context_from(self._public_context_bytes)
        return ts.ckks_vector_from(public_context, data)
