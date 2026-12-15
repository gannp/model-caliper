import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from cryptography.fernet import Fernet, InvalidToken


class CredentialError(ValueError):
    pass


class CredentialVault:
    def __init__(self, database: Path):
        database = database.resolve()
        self.key_path = database.with_name(database.name + ".credentials.key")

    def _cipher(self, *, create: bool = False) -> Fernet:
        try:
            if create and not self.key_path.exists():
                # The SQLite write transaction serializes key creation for this database.
                with NamedTemporaryFile(dir=self.key_path.parent, delete=False) as temporary:
                    path = Path(temporary.name)
                    try:
                        temporary.write(Fernet.generate_key())
                        temporary.flush()
                        os.fsync(temporary.fileno())
                        temporary.close()
                        os.replace(path, self.key_path)
                    finally:
                        temporary.close()
                        path.unlink(missing_ok=True)
            return Fernet(self.key_path.read_bytes())
        except (OSError, ValueError):
            raise CredentialError("The local credential key file could not be read or created.") from None

    def encrypt(self, key: str, *, create: bool) -> bytes:
        return self._cipher(create=create).encrypt(key.encode("ascii"))

    def decrypt(self, ciphertext: bytes) -> str:
        try:
            return self._cipher().decrypt(ciphertext).decode("ascii")
        except (InvalidToken, UnicodeDecodeError):
            raise CredentialError("The saved API key could not be decrypted.") from None
